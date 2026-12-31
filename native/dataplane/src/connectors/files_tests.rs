// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use brahma_media::audio::AudioMeta;
use brahma_media::extract::Parse;
use brahma_media::image::ImageMeta;
use brahma_media::office::{self, Office};
use brahma_media::pdf::{self, Pdf};
use brahma_media::shape::{self, Format, Shape};
use brahma_media::video::Video;
use brahma_media::{Error, Result, Rgb};
use rmcp::service::RunningService;
use rmcp::RoleClient;

/// The PDF and Office readers in this process: the test program is no parser.
struct Here;

fn no<T>() -> Result<T> {
    Err(Error::Unreadable("not in this test".into()))
}

impl Parse for Here {
    fn image(&self, _: &[u8], _: usize, _: usize, _: Duration) -> Result<(Rgb, ImageMeta)> {
        no()
    }
    fn audio(&self, _: &[u8], _: f64, _: Duration) -> Result<(Vec<f32>, AudioMeta)> {
        no()
    }
    fn video(&self, _: &[u8], _: f64, _: usize, _: Duration) -> Result<Video> {
        no()
    }
    fn pdf(&self, data: &[u8], limits: &pdf::Limits, _: Duration) -> Result<Pdf> {
        pdf::read(data, limits)
    }
    fn office(&self, data: &[u8], chars: usize, rows: usize, _: Duration) -> Result<Office> {
        office::read(data, chars, rows)
    }
    fn shape(&self, data: &[u8], format: Format, side: usize, _: Duration) -> Result<Shape> {
        shape::read(data, format, side)
    }
}

/// Reads documents in this process.
pub(crate) fn in_process() -> Arc<Extractor> {
    let (parse, models) = (Arc::new(Here), Arc::new(NoModels));
    Arc::new(Extractor::new(parse, models, Times::default()))
}

struct Case {
    dir: tempfile::TempDir,
    client: RunningService<RoleClient, ()>,
}

/// A client of the server on `dir`/docs, over a pipe in memory.
async fn begin(read_only: bool) -> Case {
    let dir = tempfile::tempdir().unwrap();
    let docs = dir.path().join("docs");
    std::fs::create_dir_all(docs.join("Leases")).unwrap();
    std::fs::write(docs.join("Leases/flat.txt"), "Rent\nis 900 a month\n").unwrap();
    std::fs::write(docs.join("notes.md"), "one\ntwo\n").unwrap();
    std::fs::write(docs.join(".env"), "KEY=rent").unwrap();
    std::fs::write(dir.path().join("outside.txt"), "rent").unwrap();
    let server = start(&[docs.display().to_string()], read_only, in_process()).unwrap();
    let (a, b) = tokio::io::duplex(1 << 16);
    tokio::spawn(async move {
        let running = server.serve(a).await.unwrap();
        running.waiting().await.unwrap();
    });
    let client = ().serve(b).await.unwrap();
    Case { dir, client }
}

impl Case {
    async fn call(&self, name: &str, args: Value) -> Res {
        let mut req = CallToolRequestParams::new(name.to_string());
        req.arguments = args.as_object().cloned();
        let r = self.client.call_tool(req).await.unwrap();
        let text = r.content[0].as_text().unwrap().text.clone();
        if r.is_error == Some(true) {
            Err(text)
        } else {
            Ok(text)
        }
    }

    async fn refused(&self, name: &str, args: Value, why: &str) {
        let e = self.call(name, args).await.unwrap_err();
        assert!(e.contains(why), "{e}");
    }

    fn docs(&self) -> PathBuf {
        self.dir.path().join("docs")
    }
}

/// A Word file with one paragraph, its parts stored as they are.
pub(crate) fn docx(text: &str) -> Vec<u8> {
    let parts = [
        (
            "[Content_Types].xml",
            r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>"#
                .to_string(),
        ),
        (
            "word/document.xml",
            format!(
                r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"#
            ),
        ),
    ];
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for (name, body) in &parts {
        let mut crc = !0u32;
        for b in body.bytes() {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
            }
        }
        let (at, n) = (out.len() as u32, body.len() as u32);
        let mut head = vec![20, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for v in [!crc, n, n] {
            head.extend(v.to_le_bytes());
        }
        head.extend((name.len() as u16).to_le_bytes());
        head.extend([0, 0]);
        out.extend(b"PK\x03\x04");
        out.extend(&head);
        out.extend(name.bytes().chain(body.bytes()));
        dir.extend(b"PK\x01\x02\x14\x00");
        dir.extend(&head);
        dir.extend([0; 10]);
        dir.extend(at.to_le_bytes());
        dir.extend(name.bytes());
    }
    let (at, n) = (out.len() as u32, dir.len() as u32);
    out.extend(&dir);
    out.extend(b"PK\x05\x06\0\0\0\0\x02\0\x02\0");
    out.extend(n.to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    out
}

#[tokio::test]
async fn a_3d_model_is_measured() {
    let c = begin(true).await;
    let obj = "v 0 0 0\nv 30 0 0\nv 0 20 0\nv 0 0 10\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    std::fs::write(c.docs().join("wedge.obj"), obj).unwrap();
    let r = c.call("read_file", json!({"path": "wedge.obj"})).await;
    let r = r.unwrap();
    assert!(r.contains("Size: 30 x 20 x 10"), "{r}");
    assert!(r.contains("Volume: 1000 cubic units"), "{r}");
}

#[tokio::test]
async fn a_folder_is_listed_read_and_searched() {
    let c = begin(true).await;
    std::fs::write(c.docs().join("Offer.docx"), docx("The rent is due")).unwrap();
    let r = c.call("list_directory", json!({})).await.unwrap();
    assert!(
        r.starts_with("Leases/\nnotes.md  8 bytes\nOffer.docx"),
        "{r}"
    );
    assert!(!r.contains(".env"), "{r}");
    let r = c.call("read_file", json!({"path": "Offer.docx"})).await;
    assert_eq!(r.unwrap().trim(), "The rent is due");
    let full = c.docs().join("notes.md").display().to_string();
    let r = c.call("read_file", json!({"path": full, "line": 2})).await;
    assert_eq!(r.unwrap(), "two\n");
    let r = c
        .call("search_files", json!({"query": "RENT"}))
        .await
        .unwrap();
    let mut found: Vec<_> = r.lines().collect();
    found.sort_unstable();
    let flat = Path::new("Leases").join("flat.txt").display().to_string() + ":1: Rent";
    assert_eq!(found, [flat.as_str(), "Offer.docx:1: The rent is due"]);
    let r = c.call("search_files", json!({"query": "lease"})).await;
    assert_eq!(r.unwrap(), "Leases/");
    let r = c.call("search_files", json!({"query": "zebra"})).await;
    assert_eq!(r.unwrap(), "Nothing found.");
}

#[tokio::test]
async fn read_only_has_no_tool_that_writes() {
    let c = begin(true).await;
    let tools = c.client.list_all_tools().await.unwrap();
    assert_eq!(tools.len(), READ_TOOLS);
    let hint = |t: &Tool| t.annotations.as_ref().and_then(|a| a.read_only_hint);
    assert!(tools.iter().all(|t| hint(t) == Some(true)));
    c.refused(
        "write_file",
        json!({"path": "a", "content": "x"}),
        "no tool named",
    )
    .await;
    let c = begin(false).await;
    let tools = c.client.list_all_tools().await.unwrap();
    let writes = tools.iter().filter(|t| hint(t) == Some(false)).count();
    assert_eq!(
        (tools.len(), writes),
        (TOOLS.len(), TOOLS.len() - READ_TOOLS)
    );
}

#[tokio::test]
async fn nothing_outside_the_folder_and_no_credentials() {
    let c = begin(false).await;
    let out = c.dir.path().join("outside.txt").display().to_string();
    for p in [
        "../outside.txt",
        "Leases/../../outside.txt",
        "/etc/passwd",
        "~",
        &out,
    ] {
        c.refused("read_file", json!({"path": p}), "outside").await;
    }
    c.refused("read_file", json!({"path": ".env"}), "credential")
        .await;
    let ssh = json!({"path": ".ssh/config", "content": "x"});
    c.refused("write_file", ssh, "credential").await;
    c.refused(
        "write_file",
        json!({"path": "../new.txt", "content": "x"}),
        "outside",
    )
    .await;
    // Windows takes the ".." away first, and then it is outside
    let why = if cfg!(windows) { "outside" } else { "link" };
    c.refused("create_directory", json!({"path": "no/../../new"}), why)
        .await;
    c.refused(
        "copy_file",
        json!({"source": "notes.md", "destination": "../n.md"}),
        "outside",
    )
    .await;
    assert!(!c.dir.path().join("n.md").exists() && !c.dir.path().join("new.txt").exists());
}

#[cfg(unix)]
#[tokio::test]
async fn a_link_is_judged_by_where_it_goes() {
    use std::os::unix::fs::symlink;
    let c = begin(false).await;
    symlink(c.dir.path().join("outside.txt"), c.docs().join("away")).unwrap();
    symlink(c.dir.path().join("nowhere"), c.docs().join("dangling")).unwrap();
    symlink(c.docs().join(".env"), c.docs().join("plain.txt")).unwrap();
    c.refused("read_file", json!({"path": "away"}), "outside")
        .await;
    c.refused("read_file", json!({"path": "plain.txt"}), "credential")
        .await;
    c.refused(
        "write_file",
        json!({"path": "dangling", "content": "x"}),
        "link",
    )
    .await;
    assert!(!c.dir.path().join("nowhere").exists());
    let r = c
        .call("search_files", json!({"query": "rent"}))
        .await
        .unwrap();
    assert_eq!(r, "Leases/flat.txt:1: Rent");
}

#[tokio::test]
async fn files_are_changed_whole_and_never_replaced_by_a_move() {
    let c = begin(false).await;
    let read = |p: &str| std::fs::read_to_string(c.docs().join(p)).unwrap();
    c.call("write_file", json!({"path": "new.txt", "content": "a b a"}))
        .await
        .unwrap();
    c.call("append_file", json!({"path": "new.txt", "content": "!"}))
        .await
        .unwrap();
    c.refused(
        "edit_file",
        json!({"path": "new.txt", "old": "a", "new": "c"}),
        "2 times",
    )
    .await;
    c.refused(
        "edit_file",
        json!({"path": "gone.txt", "old": "a", "new": "c"}),
        "not there",
    )
    .await;
    c.call(
        "edit_file",
        json!({"path": "new.txt", "old": "b", "new": "c"}),
    )
    .await
    .unwrap();
    assert_eq!(read("new.txt"), "a c a!");
    c.refused(
        "write_file",
        json!({"path": "x.docx", "content": "a"}),
        "only text",
    )
    .await;
    c.call("create_directory", json!({"path": "in/side"}))
        .await
        .unwrap();
    let taken = json!({"source": "new.txt", "destination": "notes.md"});
    c.refused("move_file", taken.clone(), "already").await;
    c.refused("copy_file", taken, "already").await;
    c.refused(
        "move_file",
        json!({"source": "in", "destination": "in/side/x"}),
        "inside",
    )
    .await;
    c.refused(
        "move_file",
        json!({"source": ".", "destination": "in/x"}),
        "stays",
    )
    .await;
    c.call(
        "copy_file",
        json!({"source": "new.txt", "destination": "in/b.txt"}),
    )
    .await
    .unwrap();
    c.call(
        "move_file",
        json!({"source": "new.txt", "destination": "in/c.txt"}),
    )
    .await
    .unwrap();
    assert!(!c.docs().join("new.txt").exists());
    assert_eq!(
        (read("in/b.txt"), read("in/c.txt")),
        ("a c a!".into(), "a c a!".into())
    );
    let left = std::fs::read_dir(c.docs()).unwrap().flatten();
    assert!(!left
        .into_iter()
        .any(|e| e.file_name().to_string_lossy().contains(".brahma")));
}

#[test]
fn a_long_file_comes_in_parts() {
    let text: String = (1..=9000).map(|n| format!("line {n}\n")).collect();
    let (mut line, mut got) = (1, String::new());
    loop {
        let p = part(&text, line).unwrap();
        let (body, note) = p.rsplit_once('\n').unwrap();
        got += body;
        got.push('\n');
        match note.rsplit_once("line=") {
            Some((_, n)) => line = n.trim_end_matches(']').parse().unwrap(),
            None => break,
        }
    }
    assert_eq!(got, text);
    let wide = "x".repeat(READ_CHARS + 5) + "\nend\n";
    assert!(part(&wide, 1).unwrap().ends_with("go on with line=2]"));
    assert!(part("a\n", 3).unwrap_err().contains("1 lines"));
}

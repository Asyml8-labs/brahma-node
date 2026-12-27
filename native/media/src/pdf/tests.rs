// SPDX-License-Identifier: AGPL-3.0-only
//! Whole files. Those in testdata/pdf were made for these tests with random words: `lo-*.pdf` by
//! LibreOffice, `scan*.pdf` by hand around pictures drawn with Pillow, the rest by reportlab,
//! encrypted (`enc-*`) by pypdf. The `.txt` files are what the node's Python parser (pypdf 6.21)
//! read in them, a form feed between pages, and `scans.rgb` the pixels it returned.

use std::io::Write;

use super::*;

const LIMITS: Limits = Limits {
    pages: 50,
    text_chars: 60_000,
    ocr_pages: 0,
    max_pixels: 60_000_000,
    side: 60,
    max_image_bytes: 25 << 20,
};

macro_rules! file {
    ($name:literal) => {
        &include_bytes!(concat!("../../testdata/pdf/", $name))[..]
    };
}

fn open(data: &[u8]) -> Pdf {
    read(data, &LIMITS).unwrap()
}

/// A PDF of these objects, numbered from 1; the first is the catalog. There is no
/// cross-reference table, so lopdf finds them by scanning.
fn pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.5\n".to_vec();
    for (i, object) in objects.iter().enumerate() {
        writeln!(out, "{} 0 obj", i + 1).unwrap();
        out.extend(object);
        out.extend(b"\nendobj\n");
    }
    out.extend(b"trailer <</Root 1 0 R>>\n%%EOF\n");
    out
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let level = flate2::Compression::default();
    let mut packed = flate2::write::ZlibEncoder::new(Vec::new(), level);
    packed.write_all(data).unwrap();
    let packed = packed.finish().unwrap();
    let mut out = format!(
        "<<{dict}/Filter/FlateDecode/Length {}>>stream\n",
        packed.len()
    )
    .into_bytes();
    out.extend(packed);
    out.extend(b"\nendstream");
    out
}

/// One page (object 3) with these resources and instructions (object 4), and more objects from 5.
fn page(resources: &str, content: &[u8], more: &[Vec<u8>]) -> Vec<u8> {
    let page = format!("<</Type/Page/Parent 2 0 R/Resources<<{resources}>>/Contents 4 0 R>>");
    let mut objects = vec![
        b"<</Type/Catalog/Pages 2 0 R>>".to_vec(),
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>".to_vec(),
        page.into_bytes(),
        stream("", content),
    ];
    objects.extend_from_slice(more);
    pdf(&objects)
}

fn helvetica() -> Vec<u8> {
    b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_vec()
}

#[test]
fn text_as_pypdf_reads_it() {
    let justified = include_str!("../../testdata/pdf/justified.txt");
    let files = [
        ("justified", file!("justified.pdf"), justified),
        // Locked with an owner's password only: opens without one.
        ("aes-256", file!("enc-empty-aes256.pdf"), justified),
        ("rc4", file!("enc-empty-rc4.pdf"), justified),
        (
            "columns",
            file!("columns.pdf"),
            include_str!("../../testdata/pdf/columns.txt"),
        ),
        (
            "spacing",
            file!("spacing.pdf"),
            include_str!("../../testdata/pdf/spacing.txt"),
        ),
        (
            "forms",
            file!("forms.pdf"),
            include_str!("../../testdata/pdf/forms.txt"),
        ),
        (
            "rotated",
            file!("rotated.pdf"),
            include_str!("../../testdata/pdf/rotated.txt"),
        ),
        (
            "subset",
            file!("subset.pdf"),
            include_str!("../../testdata/pdf/subset.txt"),
        ),
        (
            "mixed",
            file!("lo-mixed.pdf"),
            include_str!("../../testdata/pdf/lo-mixed.txt"),
        ),
        (
            "cid",
            file!("cid-STSong-Light.pdf"),
            include_str!("../../testdata/pdf/cid-STSong-Light.txt"),
        ),
    ];
    for (name, data, want) in files {
        let pdf = open(data);
        assert!(!pdf.encrypted, "{name}");
        let want: Vec<&str> = want.split('\u{c}').collect();
        assert_eq!(pdf.pages, want.len(), "{name}");
        for (got, want) in pdf.texts.iter().zip(want) {
            let words =
                |text: &str| -> Vec<String> { text.split_whitespace().map(String::from).collect() };
            assert_eq!(words(got), words(want), "{name}");
        }
    }
}

#[test]
fn right_to_left_text_in_reading_order() {
    let pdf = open(file!("lo-hebrew.pdf"));
    let text = pdf.texts[0].replace('\n', " ");
    assert!(text.starts_with("שלום עולם, זהו מסמך בדיקה עם מספרים 1234 ומילה English באמצע המשפט."));
    assert!(text.ends_with("An English line with the word שלום in it."));
}

#[test]
fn locked_blank_and_damaged_files() {
    let locked = open(file!("enc-locked.pdf"));
    assert!(locked.encrypted && locked.texts.is_empty());
    assert_eq!(locked.pages, 2);

    let blank = open(file!("blank.pdf"));
    assert_eq!(
        (blank.pages, blank.texts, blank.encrypted),
        (1, vec![String::new()], false)
    );

    // The file's last quarter is missing; pypdf gives up on it.
    let cut = open(file!("damaged-cut.pdf"));
    assert_eq!(cut.pages, 2);
    assert!(cut.texts[0].starts_with("Annual report"));

    for data in [&b"%PDF-1.4\n"[..], b"%PDF-", b"", b"not a PDF"] {
        assert!(matches!(read(data, &LIMITS), Err(Error::Unreadable(_))));
    }
    // Cut anywhere, a file is read or refused, never a panic.
    let whole = file!("lo-hebrew.pdf");
    for end in (0..whole.len()).step_by(311) {
        let _ = read(&whole[..end], &LIMITS);
    }
}

#[test]
fn reading_stops_at_the_limits() {
    let data = file!("columns.pdf");
    let few = |pages, text_chars| {
        let limits = Limits {
            pages,
            text_chars,
            ..LIMITS
        };
        read(data, &limits).unwrap()
    };
    let one = few(1, 60_000);
    assert_eq!((one.pages, one.texts.len()), (2, 1));
    let short = few(50, 1000);
    assert_eq!((short.pages, short.texts.len()), (2, 1));
    let chars = short.texts[0].chars().count();
    assert!((1200..1400).contains(&chars), "{chars}");
}

#[test]
fn scanned_pages_as_pillow_reads_them() {
    // RGB, grey, 1 bit, 1 bit inverted, CMYK, a 4-bit palette, a PNG predictor, and Group 4 fax
    // with black as 1 and as 0 (ten times the size, so scaled down). Last a CMYK JPEG by
    // Pillow, which turns the ink round when it writes one, so it was given the picture already
    // turned round. pypdf packs that one as a JPEG a second time, so it is a little off.
    let limits = Limits {
        ocr_pages: 20,
        ..LIMITS
    };
    let pdf = read(file!("scans.pdf"), &limits).unwrap();
    assert_eq!(pdf.scans.len(), 10);
    let want = file!("scans.rgb").chunks_exact(60 * 45 * 3);
    for ((page, got), want) in pdf.scans.iter().zip(want) {
        assert_eq!((got.width, got.height), (60, 45), "page {page}");
        let apart = got.rgb.iter().zip(want).map(|(a, b)| a.abs_diff(*b));
        let most = if *page == 9 { 10 } else { 1 };
        assert!(apart.max() <= Some(most), "page {page}");
    }
    assert!(open(file!("scans.pdf")).scans.is_empty());
    let first = Limits {
        ocr_pages: 1,
        ..LIMITS
    };
    assert_eq!(read(file!("scans.pdf"), &first).unwrap().scans.len(), 1);
}

#[test]
fn a_scanned_jpeg_goes_through_the_picture_reader() {
    let limits = Limits {
        ocr_pages: 1,
        ..LIMITS
    };
    let pdf = read(file!("scan-jpeg.pdf"), &limits).unwrap();
    let picture = crate::image::open(file!("page.jpg"), limits.max_pixels, limits.side);
    let want = Vec::from_iter(picture.ok().map(|(rgb, _)| (0, rgb)));
    assert_eq!(pdf.scans, want);
}

#[test]
fn pictures_without_a_file_of_their_own() {
    let limits = Limits {
        ocr_pages: 1,
        ..LIMITS
    };
    // Written into the page, and one whose colour space is named after itself.
    for data in [
        &b"q BI /W 2 /H 1 /CS /RGB /BPC 8 ID \x01\x02\x03\xff\xfe\xfd EI Q"[..],
        b"q BI /W 2 /H 1 /CS /RGB /BPC 8\r\nID\r\n\x01\x02\x03\xff\xfe\xfd\r\nEI Q",
    ] {
        let scans = read(&page("", data, &[]), &limits).unwrap().scans;
        assert_eq!(scans[0].1.rgb, [1, 2, 3, 255, 254, 253]);
    }
    let looped = page(
        "/ColorSpace<</A/A>>/XObject<</I 5 0 R>>",
        b"/I Do",
        &[stream("/Subtype/Image/Width 1/Height 1/ColorSpace/A", b"a")],
    );
    assert!(read(&looped, &limits).unwrap().scans.is_empty());
    let side = i64::MAX;
    let huge = format!("/Subtype/Image/Width {side}/Height {side}/ColorSpace/DeviceRGB");
    let huge = page("/XObject<</I 5 0 R>>", b"/I Do", &[stream(&huge, b"a")]);
    assert!(read(&huge, &limits).unwrap().scans.is_empty());
}

#[test]
fn trees_and_forms_that_loop_end() {
    let looped = pdf(&[
        b"<</Type/Catalog/Pages 2 0 R>>".to_vec(),
        b"<</Type/Pages/Kids[2 0 R 3 0 R 2 0 R 4 0 R]>>".to_vec(),
        b"<</Type/Pages/Kids[2 0 R 3 0 R]>>".to_vec(),
        b"<</Type/Page/Parent 3 0 R/Contents 5 0 R/Resources 6 0 R>>".to_vec(),
        b"5 0 R".to_vec(),
        b"7 0 R".to_vec(),
        b"6 0 R".to_vec(),
    ]);
    assert_eq!(open(&looped).pages, 1);

    // A form that draws itself, and nine more that each draw the next twice.
    let mut objects = vec![helvetica()];
    for i in 0..10 {
        let dict = format!(
            "/Subtype/Form/Resources<</Font<</F 5 0 R>>/XObject<</Me {} 0 R/Next {} 0 R>>>>",
            6 + i,
            7 + i
        );
        objects.push(stream(
            &dict,
            b"/Me Do /Next Do /Next Do BT /F 9 Tf (deep) Tj ET",
        ));
    }
    let content = b"/Me Do BT /F 9 Tf 0 -99 Td (after) Tj ET";
    let forms = page("/Font<</F 5 0 R>>/XObject<</Me 6 0 R>>", content, &objects);
    let text = &open(&forms).texts[0];
    assert!(
        text.starts_with("deep") && text.ends_with("after"),
        "{text}"
    );
}

#[test]
fn small_files_that_unpack_to_a_lot() {
    // 65 MB of instructions, over the limit for a page.
    let mut content = b"BT /F 9 Tf (text) Tj ET ".to_vec();
    content.resize(65 << 20, b' ');
    let bomb = page("/Font<</F 5 0 R>>", &content, &[helvetica()]);
    assert!(bomb.len() < 100_000);
    assert_eq!(open(&bomb).texts, [""]);

    // An object stream of 5 million numbers, which would take lopdf 600 MB. The rest is read.
    let mut numbers = b"9 0 [".to_vec();
    numbers.extend(b"0 ".repeat(5_000_000));
    let mut objects = vec![helvetica(), stream("/Type/ObjStm/N 1/First 4", &numbers)];
    let content = b"BT /F 9 Tf (text) Tj ET";
    let values = page("/Font<</F 5 0 R>>", content, &objects);
    assert_eq!(open(&values).texts, ["text"]);

    // The same stream small enough to be read.
    objects[1] = stream(
        "/Type/ObjStm/N 1/First 4",
        b"5 0 <</Type/Font/Subtype/Type1>>",
    );
    assert_eq!(
        open(&page("/Font<</F 5 0 R>>", content, &objects)).texts,
        ["text"]
    );
}

// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::office::tests::archive;
use crate::sniff::sniff;

type Solid = Vec<[[f64; 3]; 3]>;

/// A box from `at`, its sides facing outwards.
fn cuboid(at: [f64; 3], size: [f64; 3]) -> Solid {
    let p = |i: usize| std::array::from_fn(|k| at[k] + size[k] * (i >> k & 1) as f64);
    SIDES
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .map(|t| t.map(p))
        .collect()
}

/// The sides of a box whose corner `i` is at X = bit 0, Y = bit 1, Z = bit 2.
const SIDES: [[usize; 4]; 6] = [
    [0, 2, 3, 1],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 6, 7, 3],
    [0, 4, 6, 2],
    [1, 3, 7, 5],
];

/// A square plate, 40 x 40 x 5, with a round hole of radius 6 through its middle.
fn plate() -> Solid {
    const N: usize = 48;
    let turn = |i: usize| (i % N) as f64 / N as f64 * std::f64::consts::TAU;
    let hole = |i: usize, z: f64| [6.0 * turn(i).cos(), 6.0 * turn(i).sin(), z];
    let rim = |i: usize, z: f64| {
        let (s, c) = turn(i).sin_cos();
        let far = 20.0 / s.abs().max(c.abs());
        [far * c, far * s, z]
    };
    let mut out = Vec::new();
    let mut quad = |a, b, c, d| out.extend([[a, b, c], [a, c, d]]);
    for i in 0..N {
        let j = i + 1;
        quad(hole(i, 5.0), rim(i, 5.0), rim(j, 5.0), hole(j, 5.0));
        quad(hole(j, 0.0), rim(j, 0.0), rim(i, 0.0), hole(i, 0.0));
        quad(rim(i, 0.0), rim(j, 0.0), rim(j, 5.0), rim(i, 5.0));
        quad(hole(j, 0.0), hole(i, 0.0), hole(i, 5.0), hole(j, 5.0));
    }
    out
}

fn turned(s: Solid) -> Solid {
    s.into_iter().map(|[a, b, c]| [a, c, b]).collect()
}

fn binary(s: &Solid) -> Vec<u8> {
    // as some programs start it, though it is not text
    let mut out = b"solid part".to_vec();
    out.resize(80, b' ');
    out.extend((s.len() as u32).to_le_bytes());
    for t in s {
        out.extend([0; 12]);
        for v in t.iter().flatten() {
            out.extend((*v as f32).to_le_bytes());
        }
        out.extend([0; 2]);
    }
    out
}

fn ascii(name: &str, s: &Solid) -> String {
    let mut out = format!("solid {name}\n");
    for t in s {
        out += "facet normal 0 0 0\n outer loop\n";
        for [x, y, z] in t {
            out += &format!("  vertex {x:e} {y:e} {z:e}\n");
        }
        out += " endloop\nendfacet\n";
    }
    out + &format!("endsolid {name}\n")
}

/// What the file is taken for, read.
fn shape(name: &str, data: &[u8]) -> Result<Shape> {
    let f = format(name, sniff(data), data).expect("a 3D file");
    read(data, f, 0)
}

fn told(name: &str, data: &[u8]) -> String {
    shape(name, data).unwrap().text
}

fn stl(s: &Solid) -> String {
    told("a.stl", &binary(s))
}

#[track_caller]
fn has(text: &str, wants: &[&str]) {
    for want in wants {
        assert!(text.contains(want), "no {want:?} in:\n{text}");
    }
}

#[test]
fn a_box_measures_the_same_in_every_format() {
    let solid = cuboid([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]);
    let mut longer = binary(&solid);
    longer.extend(b"made with care");
    let obj = "# a box\nmtllib a.mtl\n".to_string()
        + &(0..8)
            .map(|i| {
                format!(
                    "v {} {} {}\n",
                    1 + 10 * (i & 1),
                    2 + 10 * (i & 2),
                    3 + 30 * (i >> 2)
                )
            })
            .collect::<String>()
        + &SIDES
            .iter()
            .map(|s| {
                format!(
                    "f {}/1/1 {}//2 {} \\\n {}\n",
                    s[0] + 1,
                    s[1] + 1,
                    s[2] + 1,
                    s[3] as i64 - 8
                )
            })
            .collect::<String>();
    let files = [
        ("box", binary(&solid)),
        ("box.STL", longer),
        ("box.txt", ascii("lid", &solid).into_bytes()),
        (
            "box.stl",
            ascii("lid", &solid)
                .replace('\n', "\r\n")
                .to_uppercase()
                .into_bytes(),
        ),
        ("box.obj", obj.into_bytes()),
    ];
    for (name, data) in files {
        let s = shape(name, &data).unwrap();
        has(
            &s.text,
            &[
                "12 triangles",
                "Unit: not in the file",
                "Size: 10 x 20 x 30\n",
                "Surface area: 2200 square units",
                "Volume: 6000 cubic units (6 cm³ if the unit is millimetres)",
                "Closed: yes",
                "- -Z side down (as in the file): 200 flat on the bed, 0 overhanging, 30 high",
                "- +X side down: 600 flat on the bed, 0 overhanging, 10 high",
            ],
        );
        assert_eq!(s.meta["triangles"], 12, "{name}");
        assert_eq!(s.meta["closed"], true, "{name}");
        assert!(!s.meta.contains_key("unit") && !s.text.contains("Pieces"));
    }
}

#[test]
fn only_3d_files_are_taken_for_one() {
    let is = |name: &str, data: &[u8]| format(name, sniff(data), data);
    assert_eq!(is("a.obj", b"MZ\x90\0\x03 compiled \0\0\xff\xfe"), None);
    assert_eq!(is("a.stl", b"solid ground\nis what we stand on\n"), None);
    assert_eq!(is("notes.txt", b"v 1 2 3\nand then some words\n"), None);
    assert_eq!(is("notes.txt", b"# only a comment\n"), None);
    assert_eq!(is("data", b"v 1 2 3\nv 4 5 6\n"), Some(Format::Obj));
    assert_eq!(is("a.obj", b"v 1 2 3\nodd_word 1\n"), Some(Format::Obj));
    // points after a long comment
    let late = format!("{}v 1 2 3\n", "# licence\n".repeat(2000));
    assert_eq!(is("a.obj", late.as_bytes()), Some(Format::Obj));
    let zip = archive(&[("word/document.xml", "<a/>")], None);
    assert_eq!(is("a.3mf", &zip), None);
    // a binary STL with bytes at its end needs the name
    let mut long = binary(&cuboid([0.0; 3], [1.0; 3]));
    long.push(0);
    assert_eq!(is("a.bin", &long), None);
    assert_eq!(is("a.stl", &long), Some(Format::Stl));
}

#[test]
fn obj_groups_and_faces_with_dents() {
    // an L as one six-cornered face, and a named square
    let l = "v 0 0 0\nv 4 0 0\nv 4 1 0\nv 1 1 0\nv 1 4 0\nv 0 4 0\no Bracket\nf 4 5 6 1 2 3\n\
             v 9 0 0\nv 11 0 0\nv 11 2 0\nv 9 2 0\ng Tab left\nf -4 -3 -2 -1\n";
    has(
        &told("l.obj", l.as_bytes()),
        &[
            "Surface area: 11 square",
            "\"Bracket\" 4 x 4 x 0; \"Tab left\" 2 x 2 x 0",
            "Closed: no: 10 edges with a triangle on one side only (gaps)",
            "Pieces that don't touch: 2. Their sizes: 4 x 4 x 0; 2 x 2 x 0",
            "The file itself:\nv 0 0 0\n",
        ],
    );
    for (bad, why) in [
        ("v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 4\n", "does not have"),
        ("v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 -4\n", "does not have"),
        ("v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2\n", "fewer than three"),
        (
            "v 0 0 0\nv 1 0 0\nv 1 nan 0\nf 1 2 3\n",
            "not a usable number",
        ),
        ("v 0 0 0\nv 1 0 0\nv 1 1 0\n", "no surfaces"),
        ("v 0 0 0\nv 0 0 0\nv 1 1 0\nf 1 2 3\n", "no area"),
    ] {
        let e = shape("a.obj", bad.as_bytes()).unwrap_err().to_string();
        assert!(e.contains(why), "{bad}: {e}");
    }
}

#[test]
fn round_holes_are_found_and_told_from_pins() {
    let text = stl(&plate());
    has(
        &text,
        &[
            "Closed: yes",
            "Round holes found:\n- 1 x 12 across, 5 long, along Z, centred at (0, 0, 2.5)",
        ],
    );
    assert!(!text.contains("Round outsides"), "{text}");
    // the same wall with the material on the other side
    const N: usize = 48;
    let at = |i: usize, z: f64| {
        let a = (i % N) as f64 / N as f64 * std::f64::consts::TAU;
        [4.0 * a.cos(), 4.0 * a.sin(), z]
    };
    let mut pin = Vec::new();
    for i in 0..N {
        let j = i + 1;
        pin.push([at(i, 0.0), at(j, 0.0), at(j, 20.0)]);
        pin.push([at(i, 0.0), at(j, 20.0), at(i, 20.0)]);
        pin.push([[0.0, 0.0, 20.0], at(i, 20.0), at(j, 20.0)]);
        pin.push([[0.0, 0.0, 0.0], at(j, 0.0), at(i, 0.0)]);
    }
    let text = stl(&pin);
    has(
        &text,
        &[
            "Closed: yes",
            "- 1 x 8 across, 20 long, along Z, centred at (0, 0, 10)",
        ],
    );
    assert!(!text.contains("Round holes found"), "{text}");
    // flat walls are not round
    assert!(!stl(&cuboid([0.0; 3], [9.0; 3])).contains("across"));
}

#[test]
fn what_is_wrong_with_a_surface_is_said() {
    let whole = cuboid([0.0; 3], [10.0; 3]);
    let mut open = whole.clone();
    open.pop();
    let text = stl(&open);
    has(
        &text,
        &["Closed: no: 3 edges with a triangle on one side only (gaps)"],
    );
    assert!(!text.contains("Volume:") && !text.contains("bed"), "{text}");
    let mut odd = whole.clone();
    odd[0].swap(0, 1);
    has(
        &stl(&odd),
        &["3 edges between triangles that face opposite ways"],
    );
    let mut crowded = whole.clone();
    crowded.push([whole[0][0], whole[0][1], [5.0, 5.0, 20.0]]);
    has(
        &stl(&crowded),
        &["1 edge shared by more than two triangles"],
    );
    // all of it inside out is still a solid
    has(
        &stl(&turned(whole.clone())),
        &["Volume: 1000 cubic", "surfaces face inwards"],
    );
    // corners that were rounded one by one
    let mut rough = whole;
    for (i, t) in rough.iter_mut().enumerate() {
        t[0][0] += 1e-6 * (i % 3) as f64;
    }
    has(&stl(&rough), &["Closed: yes", "Volume: 1000 cubic"]);
}

#[test]
fn pieces_and_hollows_are_counted() {
    let mut two = cuboid([0.0; 3], [10.0; 3]);
    two.extend(cuboid([20.0, 0.0, 0.0], [5.0; 3]));
    let text = stl(&two);
    has(
        &text,
        &[
            "Pieces that don't touch: 2. Their sizes: 10 x 10 x 10; 5 x 5 x 5",
            "Volume: 1125 ",
        ],
    );
    let mut hollow = cuboid([0.0; 3], [10.0; 3]);
    hollow.extend(turned(cuboid([2.0; 3], [5.0; 3])));
    has(
        &stl(&hollow),
        &["1 of them bounds an empty space inside", "Volume: 875 "],
    );
    // a table's top hangs over
    let mut table = cuboid([0.0; 3], [2.0, 2.0, 10.0]);
    table.extend(cuboid([-4.0, -4.0, 11.0], [10.0, 10.0, 1.0]));
    has(
        &stl(&table),
        &["-Z side down (as in the file): 4 flat on the bed, 100 overhanging, 12 high"],
    );
}

const HEAD: &str = "xmlns='http://schemas.microsoft.com/3dmanufacturing/core/2015/02' \
     xmlns:p='http://schemas.microsoft.com/3dmanufacturing/production/2015/06'";

/// A box as the mesh of a 3MF object.
fn mesh(size: [i32; 3]) -> String {
    let points: String = (0..8)
        .map(|i| {
            let v = |k: usize| size[k] * (i >> k & 1);
            format!("<vertex x='{}' y='{}' z='{}'/>", v(0), v(1), v(2))
        })
        .collect();
    let sides: String = SIDES
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .map(|[a, b, c]| format!("<triangle v1='{a}' v2='{b}' v3='{c}'/>"))
        .collect();
    format!("<mesh><vertices>{points}</vertices><triangles>{sides}</triangles></mesh>")
}

fn model(unit: &str, objects: &str, build: &str) -> String {
    format!("<model {unit} {HEAD}><resources>{objects}</resources><build>{build}</build></model>")
}

fn package(files: &[(&str, &str)]) -> Vec<u8> {
    archive(files, None)
}

#[test]
fn a_3mf_file_gives_its_unit_names_and_places() {
    let objects = format!(
        "<object id='1' name='Lid'>{}</object>\
         <object id='2' type='support'>{}</object>\
         <object id='3' name='Pair'><components><component objectid='1'/>\
         <component objectid='1' transform='-1 0 0 0 1 0 0 0 1 -5 0 0'/>\
         <component objectid='2'/></components></object>",
        mesh([1, 2, 3]),
        mesh([50, 50, 50])
    );
    let build = "<item objectid='3' transform='1 0 0 0 1 0 0 0 1 0 0 7'/>";
    let data = package(&[("3D/3dmodel.model", &model("unit='inch'", &objects, build))]);
    let s = shape("a.3mf", &data).unwrap();
    // two lids from X -6 to 1: one of them mirrored and still a solid
    has(
        &s.text,
        &[
            "24 triangles",
            "the file's is the inch; everything here is in millimetres",
            "Size: 177.8 x 50.8 x 76.2 mm",
            "Volume: 196644.73 mm³ (196.64 cm³)",
            "Closed: yes",
            "sizes in mm: \"Lid\" 25.4 x 50.8 x 76.2; \"Lid\" 25.4 x 50.8 x 76.2",
        ],
    );
    assert_eq!(s.meta["unit"], "inch");
    assert!(!s.text.contains("inwards") && !s.text.contains("The file itself"));
}

#[test]
fn a_3mf_file_of_several_parts_starts_where_it_says() {
    let rels =
        "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'>\
         <Relationship Id='r' Target='/3D/main.model' \
         Type='http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel'/></Relationships>";
    let main = model(
        "",
        "<object id='9' name='Plate'><components>\
         <component p:path='/3D/Objects/one.model' objectid='1'/></components></object>",
        "<item objectid='9'/>",
    );
    let one = model(
        "",
        &format!("<object id='1'>{}</object>", mesh([4, 5, 6])),
        "",
    );
    let files = [
        ("_rels/.rels", rels),
        ("3D/3dmodel.model", "not this one"),
        ("3D/main.model", &main),
        ("3D/Objects/one.model", &one),
    ];
    let text = told("a.3mf", &package(&files));
    has(
        &text,
        &[
            "Unit: millimetres, as the file says",
            "4 x 5 x 6 mm",
            "\"Plate\" 4 x 5 x 6",
        ],
    );
}

#[test]
fn a_3mf_file_made_to_do_harm_is_refused() {
    let why = |objects: &str, build: &str| {
        let data = package(&[("3D/3dmodel.model", &model("", objects, build))]);
        shape("a.3mf", &data).unwrap_err().to_string()
    };
    // in itself, and ten times ten times ten ...
    let round = "<object id='1'><components><component objectid='1'/></components></object>";
    assert!(why(round, "<item objectid='1'/>").contains("nested too deeply"));
    let mut many = format!("<object id='0'>{}</object>", mesh([1, 1, 1]));
    for i in 1..9 {
        let ten = format!("<component objectid='{}'/>", i - 1).repeat(10);
        many += &format!("<object id='{i}'><components>{ten}</components></object>");
    }
    assert!(why(&many, "<item objectid='8'/>").contains("too often"));
    assert!(why("", "<item objectid='4'/>").contains("does not have"));
    let far = "<object id='1'><mesh><vertices><vertex x='0' y='0' z='0'/></vertices>\
               <triangles><triangle v1='0' v2='1' v3='2'/></triangles></mesh></object>";
    assert!(why(far, "<item objectid='1'/>").contains("does not have"));
    let dtd = "<!DOCTYPE m [<!ENTITY a 'aaaa'>]><model>&a;</model>";
    assert!(shape("a.3mf", &package(&[("3D/3dmodel.model", dtd)])).is_err());
    // a size in the directory that would fill the memory
    let ok = model("", "", "");
    let huge = archive(&[("3D/3dmodel.model", &ok)], Some(u32::MAX - 1));
    assert!(matches!(shape("a.3mf", &huge), Err(Error::TooLarge(_))));
}

#[test]
fn damaged_files_are_refused_or_read_and_never_stop_the_reader() {
    let plain = cuboid([0.0; 3], [3.0, 4.0, 5.0]);
    let objects = format!("<object id='1' name='a'>{}</object>", mesh([1, 2, 3]));
    let three = model("unit='inch'", &objects, "<item objectid='1'/>");
    let obj = "o a\nv 0 0 0\nv 3 0 0\nv 0 2 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    let files = [
        (Format::Stl, binary(&plain)),
        (Format::Stl, ascii("a", &plain).into_bytes()),
        (Format::Obj, obj.as_bytes().to_vec()),
        (Format::ThreeMf, package(&[("3D/3dmodel.model", &three)])),
    ];
    // a fixed row of numbers that look random (xorshift)
    let mut n = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |below: usize| {
        n ^= n << 13;
        n ^= n >> 7;
        n ^= n << 17;
        (n % below as u64) as usize
    };
    for (format, whole) in files {
        assert!(read(&whole, format, 32).unwrap().views.is_some());
        for cut in (0..whole.len()).step_by(whole.len().div_ceil(300)) {
            let _ = read(&whole[..cut], format, 32);
        }
        for _ in 0..1500 {
            let mut d = whole.clone();
            for _ in 0..=next(3) {
                let at = next(d.len());
                d[at] = next(256) as u8;
            }
            let _ = read(&d, format, 32);
        }
    }
}

#[test]
fn a_file_with_too_many_triangles_is_refused() {
    let mut data = vec![0; 80];
    let n = MAX_TRIANGLES + 1;
    data.extend((n as u32).to_le_bytes());
    data.resize(84 + 50 * n, 0);
    let e = read(&data, Format::Stl, 0).unwrap_err();
    assert_eq!(
        e.to_string(),
        "the 3D model has more than 3,000,000 triangles"
    );
}

#[test]
fn names_and_lists_stay_short() {
    let mut obj = String::new();
    for i in 0..40 {
        obj += &format!(
            "o {}{i}\nv {i} 0 0\nv {i} 1 0\nv {i} 0 1\nf -3 -2 -1\n",
            "long ".repeat(50)
        );
    }
    let text = told("a.obj", obj.as_bytes());
    has(
        &text,
        &[
            "; and 28 more",
            "Pieces that don't touch: 40. The largest: ",
        ],
    );
    assert!(text.chars().count() < 2500, "{}", text.chars().count());
}

#[test]
fn the_picture_shows_the_shape_four_times() {
    let s = read(&binary(&plate()), Format::Stl, 256).unwrap();
    let v = s.views.unwrap();
    assert_eq!((v.width, v.height), (256, 256));
    let at = |x: usize, y: usize| &v.rgb[(y * 256 + x) * 3..][..3];
    let paper = at(0, 0).to_vec();
    // from above, bottom right: paper in the hole and the plate around it
    assert_eq!(at(192, 192), paper);
    assert_ne!(at(192 + 32, 192), paper);
    for (x, y) in [(0, 0), (128, 0), (0, 128), (128, 128)] {
        let drawn = (0..128 * 128).filter(|i| at(x + i % 128, y + i / 128) != paper);
        assert!(drawn.count() > 800, "nothing at {x}, {y}");
    }
    assert!(read(&binary(&plate()), Format::Stl, 0)
        .unwrap()
        .views
        .is_none());
}

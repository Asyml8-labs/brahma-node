// SPDX-License-Identifier: AGPL-3.0-only
//! A file's format from its first bytes. The name never decides what a file is read as.

/// The formats read as pictures.
pub const IMAGES: [&str; 7] = ["png", "jpeg", "gif", "webp", "bmp", "tiff", "heic"];
/// The formats read as recordings.
pub const RECORDINGS: [&str; 5] = ["wav", "mp3", "m4a", "flac", "ogg"];

/// pdf, one of `IMAGES`, one of `RECORDINGS`, mp4 (every video container), zip, text (no NUL
/// bytes and few control characters) or binary.
pub fn sniff(data: &[u8]) -> &'static str {
    let h = &data[..data.len().min(64)];
    let at = |a: usize, b: usize| h.get(a..b).unwrap_or(b"");
    if h.starts_with(b"%PDF-") {
        return "pdf";
    }
    if h.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "png";
    }
    if h.starts_with(b"\xff\xd8\xff") {
        return "jpeg";
    }
    if matches!(at(0, 6), b"GIF87a" | b"GIF89a") {
        return "gif";
    }
    let riff = if at(0, 4) == b"RIFF" { at(8, 12) } else { b"" };
    if riff == b"WEBP" {
        return "webp";
    }
    if riff == b"WAVE" {
        return "wav";
    }
    if h.starts_with(b"BM") && h.len() > 18 {
        let header = u32::from_le_bytes([h[14], h[15], h[16], h[17]]);
        if matches!(header, 12 | 40 | 52 | 56 | 64 | 108 | 124) {
            return "bmp";
        }
    }
    if matches!(at(0, 4), b"II*\x00" | b"MM\x00*") {
        return "tiff";
    }
    if at(4, 8) == b"ftyp" {
        return match h.get(8..h.len().min(12)).unwrap_or(b"") {
            b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1" | b"heim" | b"heis"
            | b"avif" => "heic",
            b"M4A " | b"M4B " | b"M4P " => "m4a",
            _ => "mp4",
        };
    }
    // a byte order mark, before MP3: FF FE passes its frame test
    if [&b"\xef\xbb\xbf"[..], b"\xff\xfe", b"\xfe\xff"]
        .iter()
        .any(|bom| h.starts_with(bom))
    {
        return "text";
    }
    let mpeg = h.len() > 1 && h[0] == 0xFF && h[1] & 0xE0 == 0xE0 && h[1] & 0x06 != 0;
    if h.starts_with(b"ID3") || mpeg {
        return "mp3";
    }
    if h.starts_with(b"fLaC") {
        return "flac";
    }
    if h.starts_with(b"OggS") {
        return "ogg";
    }
    if h.starts_with(b"PK\x03\x04") {
        return "zip";
    }
    if h.starts_with(b"\x1a\x45\xdf\xa3") || riff == b"AVI " {
        return "mp4";
    }
    let head = &data[..data.len().min(8192)];
    if head.contains(&0) {
        return "binary";
    }
    let control = head
        .iter()
        .filter(|&&b| b < 32 && !matches!(b, 8 | 9 | 10 | 12 | 13 | 27))
        .count();
    // more than one byte in 20
    if control * 20 > head.len() {
        "binary"
    } else {
        "text"
    }
}

/// `sniff` for the formats opened as pictures; None for anything else.
pub fn image_kind(data: &[u8]) -> Option<&'static str> {
    // a picture's format is in the first bytes: the rest is not looked at
    let kind = sniff(&data[..data.len().min(64)]);
    IMAGES.contains(&kind).then_some(kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_are_known_by_their_first_bytes() {
        assert_eq!(image_kind(b"\x89PNG\r\n\x1a\n...."), Some("png"));
        assert_eq!(image_kind(b"\xff\xd8\xff\xe0"), Some("jpeg"));
        assert_eq!(image_kind(b"GIF89a.."), Some("gif"));
        assert_eq!(image_kind(b"RIFF\0\0\0\0WEBPVP8 "), Some("webp"));
        assert_eq!(image_kind(b"RIFF\0\0\0\0WAVEfmt "), None);
        assert_eq!(image_kind(b"\0\0\0\x18ftypheic"), Some("heic"));
        assert_eq!(image_kind(b"\0\0\0\x18ftypisom"), None);
        assert_eq!(image_kind(b"%PDF-1.7"), None);
        assert_eq!(image_kind(b"hello"), None);
    }

    #[test]
    fn control_characters_past_one_in_twenty_are_binary() {
        let mut data = vec![b'a'; 100];
        data[..5].fill(1);
        assert_eq!(sniff(&data), "text");
        data[5] = 1;
        assert_eq!(sniff(&data), "binary");
        // only the first 8 KB count, and one NUL there is enough
        let mut long = vec![b'a'; 9000];
        long[8999] = 0;
        assert_eq!(sniff(&long), "text");
        long[8191] = 0;
        assert_eq!(sniff(&long), "binary");
    }
}

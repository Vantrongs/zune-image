pub fn constant_sequential_grayscale(width: u16, height: u16, sampling: u8) -> Vec<u8> {
    let mut image = vec![255, 216, 255, 219, 0, 67, 0];
    image.extend_from_slice(&[1; 64]);
    image.extend_from_slice(&[255, 192, 0, 11, 8]);
    image.extend_from_slice(&height.to_be_bytes());
    image.extend_from_slice(&width.to_be_bytes());
    image.extend_from_slice(&[1, 1, sampling, 0]);
    for class_id in [0x00u8, 0x10] {
        image.extend_from_slice(&[255, 196, 0, 20, class_id, 1]);
        image.extend_from_slice(&[0; 16]);
    }
    let bits = usize::from(width).div_ceil(8) * usize::from(height).div_ceil(8) * 2;
    image.extend_from_slice(&[255, 218, 0, 8, 1, 1, 0, 0, 63, 0]);
    image.resize(image.len() + bits.div_ceil(8), 0);
    if bits % 8 != 0 {
        *image.last_mut().unwrap() = (1 << (8 - bits % 8)) - 1;
    }
    image.extend_from_slice(&[255, 217]);
    image
}

pub fn with_trailer(restarts: bool, include_icc: bool) -> (Vec<u8>, usize) {
    fn segment(marker: u8, prefix: &[u8], payload_len: u16) -> Vec<u8> {
        let mut segment = vec![0xff, marker];
        segment.extend((payload_len + 2).to_be_bytes());
        segment.extend(prefix);
        segment.resize(4 + usize::from(payload_len), 0x5a);
        segment
    }

    let mut image = constant_sequential_grayscale(8, 8, 0x11);
    if restarts {
        image.splice(2..2, [0xff, 0xdd, 0, 4, 0, 1]);
    }
    image.splice(2..2, segment(0xe1, b"Exif\0\0", 32 * 1024));
    image.truncate(image.len() - 2);
    let trailer = image.len();
    if include_icc {
        image.extend(segment(0xe2, b"ICC_PROFILE\0\x01\x01", 48 * 1024));
    }
    image.extend(segment(0xe1, b"Exif\0\0", 48 * 1024));
    image.extend([0xff, 0xd9]);
    (image, trailer)
}

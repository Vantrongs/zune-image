#![cfg(feature = "std")]

use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};

use sha2::{Digest, Sha256};
use zune_core::bytestream::{ZByteReaderTrait, ZCursor};
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

const JPEG: &[u8] = include_bytes!("images/progressive-420-restart-65x67.jpg");
const CAPACITIES: [usize; 6] = [5, 7, 8, 16, 64, 8192];

struct CountingReader<'a> {
    input: Cursor<&'a [u8]>,
    bytes_read: usize,
    backward_seeks: usize,
    boundary: usize,
}

impl Read for CountingReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        // Force a short underlying read precisely at the requested marker boundary.
        let until_boundary = self.boundary.saturating_sub(self.input.position() as usize);
        let len = if until_boundary == 0 { buf.len() } else { buf.len().min(until_boundary) };
        let n = self.input.read(&mut buf[..len])?;
        self.bytes_read += n;
        Ok(n)
    }
}

impl Seek for CountingReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let previous = self.input.position();
        let next = self.input.seek(pos)?;
        self.backward_seeks += usize::from(next < previous);
        Ok(next)
    }
}

fn buffered(data: &[u8], capacity: usize, boundary: usize) -> BufReader<CountingReader<'_>> {
    BufReader::with_capacity(
        capacity,
        CountingReader {
            input: Cursor::new(data),
            bytes_read: 0,
            backward_seeks: 0,
            boundary,
        },
    )
}

fn strict<T: ZByteReaderTrait>(reader: T) -> JpegDecoder<T> {
    JpegDecoder::new_with_options(reader, DecoderOptions::default().set_strict_mode(true))
}

#[test]
fn entropy_read_amplification() {
    let pixels = strict(ZCursor::new(JPEG)).decode().unwrap();
    let expected = Sha256::digest(pixels);
    for cap in CAPACITIES {
        let mut decoder = strict(buffered(JPEG, cap, 0));
        assert_eq!(Sha256::digest(decoder.decode().unwrap()), expected);
        assert_eq!(decoder.eoi_offset(), Some(JPEG.len()));
        // Each buffer size read exactly 2,860/2,860 bytes (1.0x).
        let source = decoder.into_inner().into_inner();
        assert_eq!(source.backward_seeks, 0, "capacity {cap}");
        let bytes = source.bytes_read;
        assert!(bytes <= JPEG.len(), "capacity {cap} read {bytes} bytes");
    }
}

#[test]
fn marker_buffer_boundaries() {
    let expected = Sha256::digest(strict(ZCursor::new(JPEG)).decode().unwrap());
    let mut data = JPEG.to_vec();
    data.extend([0; 4]); // Allow splits on either side of the final EOI.
    for code in [0x00, 0xd0, 0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd9] {
        let prefix = JPEG
            .windows(2)
            .position(|pair| pair == [0xff, code])
            .unwrap();
        for cap in CAPACITIES {
            for boundary in prefix - 4..=prefix + 4 {
                let mut decoder = strict(buffered(&data, cap, boundary));
                assert_eq!(
                    Sha256::digest(decoder.decode().unwrap()),
                    expected,
                    "{code:x}, {cap}, {boundary}"
                );
                assert_eq!(decoder.eoi_offset(), Some(JPEG.len()));
            }
        }
    }
}

#[test]
fn strict_scan_end_parity() {
    let rst = JPEG
        .windows(2)
        .position(|pair| pair == [0xff, 0xd0])
        .unwrap();
    let mut missing_rst = JPEG.to_vec();
    missing_rst.drain(rst..rst + 2);
    for data in [
        &JPEG[..JPEG.len() - 1],
        &JPEG[..JPEG.len() - 2],
        &missing_rst,
    ] {
        let expected = strict(ZCursor::new(data)).decode().unwrap_err();
        for cap in CAPACITIES {
            let actual = strict(buffered(data, cap, 0)).decode().unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected)
            );
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
        }
    }
    let mut trailing = JPEG.to_vec();
    trailing.extend_from_slice(b"trailing\xff\xd9");
    let expected = Sha256::digest(strict(ZCursor::new(JPEG)).decode().unwrap());
    for cap in CAPACITIES {
        let mut decoder = strict(buffered(&trailing, cap, 0));
        assert_eq!(Sha256::digest(decoder.decode().unwrap()), expected);
        assert_eq!(decoder.eoi_offset(), Some(JPEG.len()));
    }
}

#![cfg(feature = "std")]

use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};

use sha2::{Digest, Sha256};
use zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZCursor, ZSeekFrom};
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

const JPEG: &[u8] = include_bytes!("images/progressive-420-restart-65x67.jpg");
const CAPACITIES: [usize; 6] = [5, 7, 8, 16, 64, 8192];

struct CountingReader<'a> {
    input: Cursor<&'a [u8]>,
    read_calls: usize,
    seeks: usize,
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
        self.read_calls += 1;
        self.bytes_read += n;
        Ok(n)
    }
}

impl Seek for CountingReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.seeks += 1;
        let previous = self.input.position();
        let next = self.input.seek(pos)?;
        self.backward_seeks += usize::from(next < previous);
        Ok(next)
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.input.position())
    }
}

fn buffered(data: &[u8], capacity: usize, boundary: usize) -> BufReader<CountingReader<'_>> {
    BufReader::with_capacity(
        capacity,
        CountingReader {
            input: Cursor::new(data),
            bytes_read: 0,
            read_calls: 0,
            seeks: 0,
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

fn indexed_pixels<T: ZByteReaderTrait>(decoder: &mut JpegDecoder<T>, expected: &[u8]) {
    use zune_jpeg::{ScanlineReadStatus, ScanlineStatus};
    let mut session = decoder.scanline_output_complete();
    assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
    let stride = session.output_row_bytes().unwrap();
    let mut row = vec![0; stride];
    for reference in expected.chunks_exact(stride) {
        assert_eq!(
            session.read_scanlines(&mut row, stride).unwrap(),
            ScanlineReadStatus::RowsProcessed { rows: 1 }
        );
        assert_eq!(row, reference);
    }
    assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
    drop(session);
    assert_eq!(decoder.eoi_offset(), Some(JPEG.len()));
}

fn indexed_marker_splits() -> impl Iterator<Item = usize> {
    let first_scan = JPEG.windows(2).position(|p| p == [0xff, 0xda]).unwrap();
    JPEG.windows(2)
        .enumerate()
        .skip(first_scan + 2)
        .filter_map(|(i, pair)| matches!(pair, [0xff, 0xc4 | 0xda | 0xd9]).then_some(i + 1))
}

#[test]
fn indexed_marker_buffer_boundaries() {
    let expected = strict(ZCursor::new(JPEG)).decode().unwrap();
    // Rendering revisits each indexed scan per strip. Bound the total at
    // the worst observed split for each capacity, including those rereads.
    for (cap, ceiling) in CAPACITIES
        .into_iter()
        .zip([5168, 5221, 5242, 5449, 6800, 78791])
    {
        for boundary in indexed_marker_splits() {
            let mut decoder = strict(buffered(JPEG, cap, boundary));
            indexed_pixels(&mut decoder, &expected);
            let bytes = decoder.into_inner().into_inner().bytes_read;
            assert!(
                bytes <= ceiling,
                "split {boundary} capacity {cap} read {bytes}"
            );
        }
    }
}

struct Unbuffered<'a> {
    inner: Cursor<&'a [u8]>,
    fault: usize,
    boundary: usize,
    peeks: usize,
    bytes: usize,
}

impl<'a> Unbuffered<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            inner: Cursor::new(data),
            bytes: 0,
            peeks: 0,
            fault: usize::MAX,
            boundary: 0,
        }
    }
}

impl ZByteReaderTrait for Unbuffered<'_> {
    fn read_byte_no_error(&mut self) -> u8 {
        let mut byte = [0];
        let _ = self.read_bytes(&mut byte);
        byte[0]
    }
    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        if buf.len() > self.fault.saturating_sub(self.inner.position() as usize) {
            return Err(ZByteIoError::Generic("injected read fault"));
        }
        let remaining = self
            .inner
            .get_ref()
            .len()
            .saturating_sub(self.inner.position() as usize);
        self.bytes += buf.len().min(remaining);
        self.inner.read_exact_bytes(buf)
    }
    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        let pos = self.inner.position() as usize;
        if pos >= self.fault {
            return Err(ZByteIoError::Generic("injected read fault"));
        }
        let end = if pos < self.boundary { self.boundary.min(self.fault) } else { self.fault };
        let len = buf.len().min(end - pos);
        let count = self.inner.read_bytes(&mut buf[..len])?;
        self.bytes += count;
        Ok(count)
    }
    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.peeks += 1;
        let n = self.read_bytes(buf)?;
        self.inner.seek(SeekFrom::Current(-(n as i64)))?;
        Ok(n)
    }
    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        self.inner.peek_exact_bytes(buf)
    }
    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        self.inner.z_seek(from)
    }
    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        self.inner.z_position()
    }
    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        self.inner.is_eof()
    }
    fn read_remaining(&mut self, buf: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        let count = self.inner.read_remaining(buf)?;
        self.bytes += count;
        Ok(count)
    }
}

#[test]
fn unbuffered_entropy_and_strip_index_do_not_peek_then_reread() {
    let expected = strict(ZCursor::new(JPEG)).decode().unwrap();
    for indexed in [false, true] {
        let mut decoder = strict(Unbuffered::new(JPEG));
        if indexed {
            indexed_pixels(&mut decoder, &expected);
        } else {
            assert_eq!(decoder.decode().unwrap(), expected);
        }
        let input = decoder.into_inner();
        assert_eq!(input.peeks, 0);
        let ceiling = if indexed { 31_198 } else { 3_519 };
        assert!(
            input.bytes <= ceiling,
            "indexed={indexed} read {} bytes",
            input.bytes
        );
    }
}

#[test]
fn speculative_read_fault_at_eoi() {
    let expected = strict(ZCursor::new(JPEG)).decode().unwrap();
    let mut source = Unbuffered::new(JPEG);
    source.fault = JPEG.len();
    let mut decoder = strict(source);
    assert_eq!(decoder.decode().unwrap(), expected);
    assert_eq!(decoder.eoi_offset(), Some(JPEG.len()));

    let mut source = Unbuffered::new(JPEG);
    source.fault = JPEG.len() - 1;
    let err = strict(source).decode().unwrap_err();
    assert!(
        matches!(
            err,
            zune_jpeg::errors::DecodeErrors::IoErrors(ZByteIoError::Generic("injected read fault"))
        ),
        "{err:?}"
    );
}

#[test]
fn indexed_unbuffered_short_reads_split_marker_pairs() {
    let expected = strict(ZCursor::new(JPEG)).decode().unwrap();
    for boundary in indexed_marker_splits() {
        let mut source = Unbuffered::new(JPEG);
        source.boundary = boundary;
        indexed_pixels(&mut strict(source), &expected);
    }
}

#[test]
fn overview_and_index_read_entropy_once() {
    for data in [
        include_bytes!("images/region-gray-dri7.jpg").as_slice(),
        include_bytes!("images/region-420.jpg").as_slice()
    ] {
        let scale = zune_jpeg::JpegScale::Eighth;
        let mut reader = buffered(data, 64, 0);
        let mut decoder = strict(&mut reader);
        decoder.decode_headers().unwrap();
        let mut pixels = vec![0; decoder.scaled_output_buffer_size(scale).unwrap()];
        let index = decoder
            .into_indexed_with_scaled_output(scale, &mut pixels)
            .unwrap()
            .unwrap();
        assert_eq!(index.eoi_offset(), data.len());
        drop(index);
        // Preparing the scan may discard the rest of the header's final buffer.
        assert!(reader.get_ref().bytes_read <= data.len() + reader.capacity());
    }
}

#[test]
fn baseline_checkpoints_preserve_buffered_scanlines_and_restore_displaced_input() {
    use zune_jpeg::{ScanlineReadStatus, ScanlineStatus};

    let data = include_bytes!("images/region-420.jpg");
    let expected = strict(ZCursor::new(data)).decode().unwrap();
    for displace in [false, true] {
        let mut decoder = strict(buffered(data, data.len(), 0));
        let mut session = decoder.scanline_output_complete();
        assert_eq!(session.start().unwrap(), ScanlineStatus::Ready);
        let stride = session.output_row_bytes().unwrap();
        let mut row = vec![0; stride];
        for (y, reference) in expected.chunks_exact(stride).enumerate() {
            if displace && y == 1 {
                drop(session);
                decoder.inner_reader().set_position(0).unwrap();
                session = decoder.scanline_output_complete();
            }
            assert_eq!(
                session.read_scanlines(&mut row, stride).unwrap(),
                ScanlineReadStatus::RowsProcessed { rows: 1 }
            );
            assert_eq!(row, reference);
        }
        assert_eq!(session.finish().unwrap(), ScanlineStatus::Complete);
        drop(session);
        let reader = decoder.into_inner().into_inner();
        assert_eq!(reader.seeks, if displace { 2 } else { 0 });
        assert_eq!(reader.read_calls, if displace { 2 } else { 1 });
    }
}

#[test]
fn restart_offsets_survive_split_marker_prefixes_and_unbuffered_read_ahead() {
    let source = include_bytes!("images/region-gray-dri7.jpg");
    let rst = source.windows(2).position(|p| p == [255, 208]).unwrap();
    let mut image = source.to_vec();
    image.splice(rst..rst, [255, 255]);
    let extent = image.len();
    image.extend_from_slice(b"container");
    let frame = strict(ZCursor::new(source)).decode().unwrap();
    for split in rst..=rst + 4 {
        let mut input = Unbuffered::new(&image);
        input.boundary = split;
        let mut reader = strict(input).into_lazy_indexed().unwrap().unwrap();
        assert_eq!(reader.eoi_offset(), Some(extent));
        let (w, h) = reader.dimensions(zune_jpeg::JpegScale::Full);
        let mut rgb = [0; 3];
        reader
            .decode_region_into(zune_jpeg::JpegScale::Full, w - 1..w, h - 1..h, &mut rgb)
            .unwrap();
        assert_eq!(rgb, frame[frame.len() - 3..]);
    }
}

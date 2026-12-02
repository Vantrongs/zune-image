#![cfg(feature = "std")]

use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};
use zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZReader};

#[test]
fn resident_peeks_preserve_the_resident_buffer() {
    let source = b"abcdefghij";
    let mut input = BufReader::with_capacity(5, Cursor::new(source));
    let mut pair = [0; 2];
    assert_eq!(input.peek_bytes(&mut pair).unwrap(), 2);
    assert_eq!(&pair, b"ab");
    input.peek_exact_bytes(&mut pair).unwrap();
    assert_eq!(input.buffer(), b"abcde");
    input.consume(1);
    let mut reader = ZReader::new(input);
    assert_eq!(reader.peek_at(2, 2).unwrap(), b"de");
    assert_eq!(reader.position().unwrap(), 1);
    assert_eq!(reader.consume().buffer(), b"bcde");
}

#[test]
fn peeks_across_buffers_restore_the_logical_position() {
    let mut reader = ZReader::new(BufReader::with_capacity(3, Cursor::new(b"abcdefghij")));
    assert_eq!(reader.skip(1).unwrap(), 1);
    assert_eq!(reader.peek_at(2, 5).unwrap(), b"defgh");
    assert_eq!(reader.position().unwrap(), 1);
    assert!(matches!(
        reader.peek_at(2, 8),
        Err(ZByteIoError::NotEnoughBytes(7, 8))
    ));
    assert_eq!(reader.position().unwrap(), 1);
    assert!(reader.peek_at(3, usize::MAX).is_err());
    assert_eq!(reader.position().unwrap(), 1);
    assert_eq!(reader.skip(12).unwrap(), 13);
    assert_eq!(reader.rewind(4).unwrap(), 9);
    assert_eq!(reader.read_u8_err().unwrap(), b'j');
    assert!(reader.rewind(11).is_err());
}

// One byte of this stream is readable before the underlying device fails.
struct Faulty(Cursor<&'static [u8]>);

impl Read for Faulty {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.0.position() == 1 {
            return Err(std::io::Error::other("read failure"));
        }
        let count = buf.len().min(1);
        self.0.read(&mut buf[..count])
    }
}
impl Seek for Faulty {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

#[test]
fn partial_io_errors_roll_back_and_unreadable_ranges_can_be_skipped() {
    let mut input = BufReader::with_capacity(1, Faulty(Cursor::new(b"abcd")));
    for peek in [false, true] {
        let mut bytes = [0; 2];
        let result = if peek {
            input.peek_exact_bytes(&mut bytes)
        } else {
            input.read_exact_bytes(&mut bytes)
        };
        assert!(
            matches!(result, Err(ZByteIoError::StdIoError(e)) if e.kind() == std::io::ErrorKind::Other)
        );
        assert_eq!(input.stream_position().unwrap(), 0);
    }
    input.fill_buf().unwrap();
    input.consume(1);
    let mut reader = ZReader::new(input);
    assert_eq!(reader.peek_at(1, 1).unwrap(), b"c");
    assert_eq!(reader.position().unwrap(), 1);
    assert_eq!(reader.skip(1).unwrap(), 2);
    assert_eq!(reader.read_u8_err().unwrap(), b'c');
}

#[test]
fn an_empty_buffer_is_not_necessarily_eof() {
    let mut input = BufReader::with_capacity(0, Cursor::new(b"abc"));
    assert!(!input.is_eof().unwrap());
    let mut bytes = [0; 2];
    assert_eq!(input.peek_bytes(&mut bytes).unwrap(), 2);
    assert_eq!(&bytes, b"ab");
    assert_eq!(input.stream_position().unwrap(), 0);
    let mut reader = ZReader::new(input);
    assert_eq!(
        reader.consume_buffered(|_| panic!("empty buffer")).unwrap(),
        None
    );
    assert_eq!(reader.read_fixed_bytes_or_error::<3>().unwrap(), *b"abc");
    assert!(reader.eof().unwrap());
}

struct Forward<T>(T);
impl<T: Read> Read for Forward<T> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}
impl<T: BufRead> BufRead for Forward<T> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.0.fill_buf()
    }
    fn consume(&mut self, n: usize) {
        self.0.consume(n);
    }
}
impl<T: Seek> Seek for Forward<T> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

#[test]
fn forwarding_seek_preserves_skip_and_peek_positions() {
    let source = BufReader::with_capacity(3, Cursor::new(b"abcdefgh"));
    let mut reader = ZReader::new(Forward(source));
    assert_eq!(reader.skip(1).unwrap(), 1);
    assert_eq!(reader.read_u8_err().unwrap(), b'b');
    assert_eq!(reader.peek_at(1, 4).unwrap(), b"defg");
    assert_eq!(reader.position().unwrap(), 2);
    assert_eq!(reader.read_u8_err().unwrap(), b'c');
}

#[test]
fn cold_skip_never_reads() {
    struct SeekOnly(Cursor<&'static [u8]>);
    impl Read for SeekOnly {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("skip issued a read")
        }
    }
    impl Seek for SeekOnly {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(pos)
        }
    }
    let mut reader = ZReader::new(BufReader::with_capacity(
        3,
        SeekOnly(Cursor::new(b"abcdefgh")),
    ));
    assert_eq!(reader.skip(5).unwrap(), 5);
    assert_eq!(reader.position().unwrap(), 5);
}

struct SeekProbe {
    inner: Cursor<&'static [u8]>,
    calls: usize,
    fail_rollback: bool,
}
impl Read for SeekProbe {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.calls += 1;
        self.inner.read(buf)
    }
}
impl Seek for SeekProbe {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.calls += 1;
        if self.inner.position() >= 8
            && matches!(pos, SeekFrom::Current(n) if n < 0)
            && self.fail_rollback
        {
            self.fail_rollback = false;
            return Err(std::io::Error::other("rollback failed"));
        }
        self.inner.seek(pos)
    }
}
fn probe() -> BufReader<SeekProbe> {
    BufReader::with_capacity(
        3,
        SeekProbe {
            inner: Cursor::new(b"abcdefghij"),
            calls: 0,
            fail_rollback: false,
        },
    )
}

#[test]
fn zero_skip_preserves_buffer_without_io() {
    let mut buf = probe();
    buf.fill_buf().unwrap();
    buf.consume(1);
    let calls = buf.get_ref().calls;
    let mut reader = ZReader::new(buf);
    assert_eq!(reader.skip(0).unwrap(), 0);
    let mut buf = reader.consume();
    assert_eq!(buf.get_ref().calls, calls);
    assert_eq!(buf.buffer(), b"bc");
    assert_eq!(buf.stream_position().unwrap(), 1);
}

#[test]
fn cross_buffer_peek_recovers_position_after_inner_rollback_fails() {
    let mut buf = probe();
    buf.get_mut().fail_rollback = true;
    let mut reader = ZReader::new(buf);
    reader.skip(1).unwrap();
    let err = reader.peek_at(2, 5).unwrap_err();
    assert!(matches!(err, ZByteIoError::StdIoError(e) if e.to_string() == "rollback failed"));
    assert_eq!(reader.position().unwrap(), 1);
    assert_eq!(reader.read_u8_err().unwrap(), b'b');
}

#![cfg(feature = "std")]

use std::io;
use std::io::SeekFrom;

use crate::bytestream::reader::{ZByteIoError, ZSeekFrom};
use crate::bytestream::{ZByteReaderTrait, ZCursor};
// note (cae): If Rust ever stabilizes trait specialization, specialize this for Cursor
impl<T: io::BufRead + io::Seek> ZByteReaderTrait for T {
    #[inline(always)]
    fn read_byte_no_error(&mut self) -> u8 {
        let mut buf = [0];
        let _ = self.read(&mut buf);
        buf[0]
    }
    #[inline(always)]
    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        let mut bytes_read = 0;

        while bytes_read < buf.len() {
            match self.read(&mut buf[bytes_read..]) {
                Ok(0) => {
                    rewind_read(self, bytes_read)?;
                    return Err(ZByteIoError::NotEnoughBytes(bytes_read, buf.len()));
                }
                Ok(bytes) => {
                    bytes_read += bytes;
                }
                Err(e) => {
                    rewind_read(self, bytes_read)?;
                    return Err(e.into());
                }
            }
        }

        Ok(())
    }

    //#[inline]
    // fn read_const_bytes<const N: usize>(&mut self, buf: &mut [u8; N]) -> Result<(), ZByteIoError> {
    //     self.read_exact_bytes(buf)
    // }
    //
    // fn read_const_bytes_no_error<const N: usize>(&mut self, buf: &mut [u8; N]) {
    //     let _ = self.read_const_bytes(buf);
    // }

    #[inline(always)]
    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.read(buf).map_err(ZByteIoError::from)
    }

    #[inline(always)]
    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        let available = self.fill_buf()?;
        if available.is_empty() {
            return peek_unbuffered(self, buf);
        }
        let count = buf.len().min(available.len());
        buf[..count].copy_from_slice(&available[..count]);
        Ok(count)
    }

    #[inline]
    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        if buf.is_empty() {
            return Ok(());
        }
        if let Some(bytes) = self.fill_buf()?.get(..buf.len()) {
            buf.copy_from_slice(bytes);
            return Ok(());
        }
        self.read_exact_bytes(buf)?;
        rewind_read(self, buf.len())
    }

    #[inline]
    fn consume_buffered(
        &mut self, select: impl FnOnce(&[u8]) -> usize,
    ) -> Result<Option<usize>, ZByteIoError> {
        let buf = self.fill_buf()?;
        if buf.is_empty() {
            return Ok(None);
        }
        let count = select(buf);
        assert!(count <= buf.len());
        self.consume(count);
        Ok(Some(count))
    }

    #[inline]
    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        if let ZSeekFrom::Current(offset) = from {
            if offset == 0 {
                return self.z_position();
            }
            if let Ok(count) = usize::try_from(offset) {
                // A seek can succeed even on an unreadable range. Only consume
                // when both the range and its resulting position are known.
                if self.fill_buf().is_ok_and(|buf| count <= buf.len()) {
                    if let Some(end) = self
                        .stream_position()
                        .ok()
                        .and_then(|p| p.checked_add(offset as u64))
                    {
                        self.consume(count);
                        return Ok(end);
                    }
                }
            }
        }
        self.seek(from.to_std_seek()).map_err(ZByteIoError::from)
    }

    #[inline(always)]
    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        Ok(self.fill_buf()?.is_empty() && peek_unbuffered(self, &mut [0])? == 0)
    }

    #[inline(always)]
    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        self.stream_position().map_err(ZByteIoError::from)
    }

    #[inline(always)]
    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        self.read_to_end(sink).map_err(ZByteIoError::from)
    }
}

// A zero-capacity BufReader has an empty fill_buf even when Read still has data.
fn peek_unbuffered(
    reader: &mut (impl io::Read + io::Seek), buf: &mut [u8],
) -> Result<usize, ZByteIoError> {
    let count = reader.read(buf)?;
    rewind_read(reader, count)?;
    Ok(count)
}

fn rewind_read(reader: &mut impl io::Seek, count: usize) -> Result<(), ZByteIoError> {
    if count != 0 {
        reader.seek(SeekFrom::Current(-i64::try_from(count)?))?;
    }
    Ok(())
}

impl<T: AsRef<[u8]>> std::io::Read for ZCursor<T> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.read_bytes_impl(buf)
            .map_err(|e| std::io::Error::other(format!("{e:?}")))
    }
}

impl<T: AsRef<[u8]>> std::io::BufRead for ZCursor<T> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        Ok(ZCursor::split(self).1)
    }

    fn consume(&mut self, amount: usize) {
        self.position += amount;
    }
}

impl<T: AsRef<[u8]>> std::io::Seek for ZCursor<T> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        let (base_pos, offset) = match pos {
            std::io::SeekFrom::Start(n) => {
                self.position = n as usize;
                return Ok(n);
            }
            std::io::SeekFrom::End(n) => (self.stream.as_ref().len(), n as isize),
            std::io::SeekFrom::Current(n) => (self.position, n as isize)
        };
        match base_pos.checked_add_signed(offset) {
            Some(n) => {
                self.position = n;
                Ok(self.position as u64)
            }
            None => Err(std::io::Error::other(
                "Negative seek"
            ))
        }
    }
}

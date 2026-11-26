/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! This file contains a single struct `HuffmanTable` that
//! stores Huffman tables needed during `BitStream` decoding.
#![allow(clippy::similar_names, clippy::module_name_repetitions)]

use alloc::string::ToString;

use crate::errors::DecodeErrors;

/// Determines how many bits of lookahead we have for our bitstream decoder.
pub const HUFF_LOOKAHEAD: u8 = 9;

/// A struct which contains necessary tables for decoding a JPEG
/// huffman encoded bitstream
#[derive(Clone)]
pub struct HuffmanTable {
    // element `[0]` of each array is unused
    /// largest code of length k
    pub(crate) maxcode: [i32; 18],
    /// offset for codes of length k
    /// Answers the question, where do code-lengths of length k end
    /// Element 0 is unused
    pub(crate) offset:  [i32; 18],
    /// lookup table for fast decoding
    ///
    /// top  bits above HUFF_LOOKAHEAD contain the code length.
    ///
    /// Lower (8) bits contain the symbol in order of increasing code length.
    pub(crate) lookup:  [i32; 1 << HUFF_LOOKAHEAD],

    /// A table which can be used to decode small AC coefficients and
    /// do an equivalent of receive_extend
    pub(crate) ac_lookup: Option<[i16; 1 << HUFF_LOOKAHEAD]>,

    /// Directly represent contents of a JPEG DHT marker
    ///
    /// \# number of symbols with codes of length `k` bits
    // bits[0] is unused
    /// Symbols in order of increasing code length
    pub(crate) values: [u8; 256]
}

pub(crate) struct HuffmanDefinition<'a> {
    codes: [u8; 17],
    symbols: &'a [u8],
    is_dc: bool
}

impl<'a> HuffmanDefinition<'a> {
    pub(crate) fn new(
        codes: [u8; 17], symbols: &'a [u8], dc_limit: Option<u8>
    ) -> Result<Self, DecodeErrors> {
        // The all-ones code must remain unused at every depth.
        let mut available = 1i32;
        for &count in &codes[1..] {
            available = 2 * available - i32::from(count);
            if available <= 0 {
                return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
            }
        }
        if dc_limit.is_some_and(|limit| symbols.iter().any(|&s| s > limit)) {
            return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
        }
        Ok(Self { codes, symbols, is_dc: dc_limit.is_some() })
    }

    pub(crate) fn expand(self) -> HuffmanTable {
        let mut values = [0; 256];
        values[..self.symbols.len()].copy_from_slice(self.symbols);
        let too_long_code = (i32::from(HUFF_LOOKAHEAD) + 1) << HUFF_LOOKAHEAD;
        let mut table = HuffmanTable {
            maxcode: [0; 18],
            offset: [0; 18],
            lookup: [too_long_code; 1 << HUFF_LOOKAHEAD],
            values,
            ac_lookup: None
        };
        table.make_derived_table(self.is_dc, &self.codes);
        table
    }
}

impl HuffmanTable {
    pub(crate) fn validate_dc_symbol_limit(&self, limit: u8) -> Result<(), DecodeErrors> {
        if self.values.iter().any(|&symbol| symbol > limit) {
            return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
        }
        Ok(())
    }

    /// Create a new huffman tables with values that aren't fixed
    /// used by fill_mjpeg_tables
    pub fn new_unfilled(
        codes: &[u8; 17], values: &[u8], is_dc: bool, _is_progressive: bool
    ) -> Result<HuffmanTable, DecodeErrors> {
        Ok(HuffmanDefinition::new(*codes, values, is_dc.then_some(15))?.expand())
    }

    /// Compute derived values for a Huffman table
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::explicit_counter_loop,
    )]
    fn make_derived_table(&mut self, is_dc: bool, bits: &[u8; 17]) {
        // build a list of code size
        let mut huff_size = [0; 257];
        // Huffman code lengths
        let mut huff_code: [u32; 257] = [0; 257];
        // figure C.1 make table of Huffman code length for each symbol
        let mut p = 0;

        for l in 1..=16 {
            let mut i = i32::from(bits[l]);
            // table overrun is checked before ,so we dont need to check
            while i != 0 {
                huff_size[p] = l as u8;
                p += 1;
                i -= 1;
            }
        }

        huff_size[p] = 0;

        let num_symbols = p;
        // Generate the codes themselves
        let mut code = 0;
        let mut si = i32::from(huff_size[0]);

        p = 0;

        while huff_size[p] != 0 {
            while i32::from(huff_size[p]) == si {
                huff_code[p] = code;
                code += 1;
                p += 1;
            }
            // maximum code of length si, pre-shifted by 16-k bits
            self.maxcode[si as usize] = (code << (16 - si)) as i32;
            code <<= 1;
            si += 1;
        }

        // Figure F.15 generate decoding tables for bit-sequential decoding
        p = 0;

        for l in 0..=16 {
            if bits[l] == 0 {
                // -1 if no codes of this length
                self.maxcode[l] = -1;
            } else {
                // offset[l]=codes[index of 1st symbol of code length l
                // minus minimum code of length l]
                self.offset[l] = (p as i32) - (huff_code[p]) as i32;
                p += usize::from(bits[l]);
            }
        }

        self.offset[17] = 0;
        // we ensure that decode terminates
        self.maxcode[17] = 0x000F_FFFF;

        /*
         * Compute lookahead tables to speed up decoding.
         * First we set all the table entries to 0(left justified), indicating "too long";
         * (Note too long was set during initialization)
         * then we iterate through the Huffman codes that are short enough and
         * fill in all the entries that correspond to bit sequences starting
         * with that code.
         */

        p = 0;

        for l in 1..=HUFF_LOOKAHEAD {
            let entries = 1 << (HUFF_LOOKAHEAD - l);
            for _ in 1..=i32::from(bits[usize::from(l)]) {
                // l -> Current code length,
                // p => Its index in self.code and self.values
                // Every bit sequence starting with this left-justified code decodes to it.
                let look_bits = (huff_code[p] as usize) << (HUFF_LOOKAHEAD - l);
                self.lookup[look_bits..look_bits + entries]
                    .fill((i32::from(l) << HUFF_LOOKAHEAD) | i32::from(self.values[p]));

                p += 1;
            }
        }
        // build an ac table that does an equivalent of decode and receive_extend
        if !is_dc {
            let fast_ac = self.ac_lookup.insert([0; 1 << HUFF_LOOKAHEAD]);
            for i in 0..num_symbols {
                let code_length = huff_size[i];

                // Codes come in order of length.
                if code_length > HUFF_LOOKAHEAD {
                    break;
                }
                let start = (huff_code[i] << (HUFF_LOOKAHEAD - code_length)) as usize;
                let entries = &mut fast_ac[start..start + (1 << (HUFF_LOOKAHEAD - code_length))];

                let rs = self.values[i];
                let run = i16::from(rs >> 4);
                let mag_bits = i16::from(rs & 15);
                let len = i16::from(code_length);

                if mag_bits == 0 || (len + mag_bits) > i16::from(HUFF_LOOKAHEAD) {
                    continue;
                }
                // The magnitude code is the top `mag_bits` of the bits after the code.
                let shift = i16::from(HUFF_LOOKAHEAD) - len - mag_bits;
                let positive_threshold = 1 << (mag_bits - 1);
                for (suffix, entry) in entries.iter_mut().enumerate() {
                    let mut coefficient = (suffix >> shift) as i16;

                    if coefficient < positive_threshold {
                        coefficient += (!0_i16 << mag_bits) + 1;
                    }

                    *entry = if (-128..=127).contains(&coefficient) {
                        (coefficient << 8) + (run << 4) + (len + mag_bits)
                    } else {
                        0
                    };
                }
            }
        }
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Minimal reader for 2-D little-endian `float32` `.npy` files — the format
//! `--directions` takes (one refusal direction per layer, `[layers, hidden]`).

use anyhow::{bail, Context, Result};
use std::path::Path;

/// Read a C-order `<f4` 2-D array: returns its rows.
pub fn read_f32_2d(path: &Path) -> Result<Vec<Vec<f32>>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_f32_2d(&bytes).with_context(|| format!("parsing {}", path.display()))
}

fn parse_f32_2d(b: &[u8]) -> Result<Vec<Vec<f32>>> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        bail!("not a .npy file");
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => {
            if b.len() < 12 {
                bail!("truncated .npy header");
            }
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        }
        v => bail!("unsupported .npy version {v}"),
    };
    let header = std::str::from_utf8(
        b.get(start..start + hlen)
            .context("truncated .npy header")?,
    )?;
    let squash: String = header.chars().filter(|c| !c.is_whitespace()).collect();
    if !squash.contains("'descr':'<f4'") {
        bail!("expected little-endian float32 ('<f4'), header: {header}");
    }
    if !squash.contains("'fortran_order':False") {
        bail!("expected C-order array");
    }
    let shape = squash
        .split("'shape':(")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .context("no shape in .npy header")?;
    let dims: Vec<usize> = shape
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse())
        .collect::<std::result::Result<_, _>>()?;
    let [rows, cols] = dims[..] else {
        bail!("expected a 2-D array, got shape ({shape})");
    };
    let data = &b[start + hlen..];
    if data.len() != rows * cols * 4 {
        bail!("data is {} bytes, expected {}", data.len(), rows * cols * 4);
    }
    Ok(data
        .chunks_exact(cols * 4)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::parse_f32_2d;

    fn npy(header: &str, vals: &[f32]) -> Vec<u8> {
        let mut h = header.to_string();
        while !(10 + h.len() + 1).is_multiple_of(64) {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn reads_rows() {
        let b = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }",
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        assert_eq!(
            parse_f32_2d(&b).unwrap(),
            vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]
        );
    }

    #[test]
    fn rejects_wrong_dtype_and_rank() {
        let f8 = npy(
            "{'descr': '<f8', 'fortran_order': False, 'shape': (1, 1), }",
            &[0.0, 0.0],
        );
        assert!(parse_f32_2d(&f8).is_err());
        let one_d = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (3,), }",
            &[0.0; 3],
        );
        assert!(parse_f32_2d(&one_d).is_err());
    }
}

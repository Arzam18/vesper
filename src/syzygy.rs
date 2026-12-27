//! Syzygy Endgame Tablebase probing (WDL + DTZ) via pure-Rust `shakmaty-syzygy`.
//!
//! Designed for **0% middlegame NPS overhead**: when no tablebases are loaded
//! (`MAX_PIECES == 0`) or `pos.occ[2].count_ones() > max_pieces()`, callers skip
//! probing via a single predicted-not-taken atomic load.

use crate::position::Position;
use crate::types::Move;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Position as ShakmatyPosition};
use shakmaty_syzygy::{AmbiguousWdl, Tablebase};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

static TB: RwLock<Option<Arc<Tablebase<Chess>>>> = RwLock::new(None);
static MAX_PIECES: AtomicU32 = AtomicU32::new(0);
static PROBE_DEPTH: AtomicU32 = AtomicU32::new(1);
static PROBE_LIMIT: AtomicU32 = AtomicU32::new(7);
static RULE50: AtomicBool = AtomicBool::new(true);
static TB_HITS: AtomicU64 = AtomicU64::new(0);

/// Maximum number of pieces supported by currently loaded tablebases (`0` if none).
#[inline(always)]
pub fn max_pieces() -> u32 {
    MAX_PIECES.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn probe_depth() -> i32 {
    PROBE_DEPTH.load(Ordering::Relaxed) as i32
}

#[inline(always)]
pub fn probe_limit() -> u32 {
    PROBE_LIMIT.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn rule50() -> bool {
    RULE50.load(Ordering::Relaxed)
}

pub fn set_probe_depth(d: i32) {
    PROBE_DEPTH.store(d.clamp(1, 100) as u32, Ordering::Relaxed);
}

pub fn set_probe_limit(n: u32) {
    PROBE_LIMIT.store(n.min(7), Ordering::Relaxed);
}

pub fn set_rule50(v: bool) {
    RULE50.store(v, Ordering::Relaxed);
}

pub fn reset_hits() {
    TB_HITS.store(0, Ordering::Relaxed);
}

#[inline(always)]
pub fn hits() -> u64 {
    TB_HITS.load(Ordering::Relaxed)
}

/// Load Syzygy `.rtbw` / `.rtbz` files from one or more directories separated by
/// `:` (Unix/macOS) or `;` (Windows). Passing an empty string or `<empty>` unloads.
pub fn load_paths(raw: &str) -> Result<(usize, u32), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "<empty>"
        || trimmed.eq_ignore_ascii_case("none")
    {
        *TB.write().unwrap() = None;
        MAX_PIECES.store(0, Ordering::Relaxed);
        return Ok((0, 0));
    }

    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut tb = Tablebase::<Chess>::new();
    let mut total_files = 0usize;
    let mut errs = Vec::new();
    for dir in trimmed.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
        match tb.add_directory(dir) {
            Ok(n) => total_files += n,
            Err(e) => errs.push(format!("{dir}: {e}")),
        }
    }

    if total_files == 0 && !errs.is_empty() {
        return Err(format!("syzygy: {}", errs.join("; ")));
    }

    let max_p = tb.max_pieces().min(7) as u32;
    if max_p == 0 {
        *TB.write().unwrap() = None;
        MAX_PIECES.store(0, Ordering::Relaxed);
        return Ok((0, 0));
    }

    *TB.write().unwrap() = Some(Arc::new(tb));
    MAX_PIECES.store(max_p, Ordering::Relaxed);
    Ok((total_files, max_p))
}

#[inline]
fn to_shakmaty(pos: &Position) -> Option<Chess> {
    let fen_str = pos.fen();
    let fen: Fen = fen_str.parse().ok()?;
    let mode = if pos.chess960 {
        CastlingMode::Chess960
    } else {
        CastlingMode::Standard
    };
    fen.into_position(mode).ok()
}

/// Outcome of an in-search WDL tablebase probe.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TbWdl {
    Win,
    Draw,
    Loss,
}

/// Fast in-search WDL probe (returns `None` if unavailable or not eligible).
pub fn probe_wdl(pos: &Position) -> Option<TbWdl> {
    let max_p = max_pieces().min(probe_limit());
    if max_p < 3 || pos.castling != 0 || pos.halfmove != 0 {
        return None;
    }
    let pieces = pos.occ[2].count_ones();
    if pieces > max_p {
        return None;
    }
    let tb = TB.read().ok()?.clone()?;
    let chess_pos = to_shakmaty(pos)?;
    let awdl = tb.probe_wdl(&chess_pos).ok()?;
    TB_HITS.fetch_add(1, Ordering::Relaxed);
    let r50 = rule50();
    let res = match awdl {
        AmbiguousWdl::Win => TbWdl::Win,
        AmbiguousWdl::Loss => TbWdl::Loss,
        AmbiguousWdl::CursedWin | AmbiguousWdl::MaybeWin => {
            if r50 { TbWdl::Draw } else { TbWdl::Win }
        }
        AmbiguousWdl::BlessedLoss | AmbiguousWdl::MaybeLoss => {
            if r50 { TbWdl::Draw } else { TbWdl::Loss }
        }
        AmbiguousWdl::Draw => TbWdl::Draw,
    };
    Some(res)
}

/// Result of a root DTZ / WDL probe.
pub struct RootProbe {
    pub best_move: Move,
    pub wdl: TbWdl,
    pub dtz: i32,
}

/// Probe root position using DTZ tables to pick an optimal move immediately
/// (respecting `Syzygy50MoveRule` and avoiding 50-move draw traps).
pub fn probe_root(pos: &Position) -> Option<RootProbe> {
    let max_p = max_pieces().min(probe_limit());
    if max_p < 3 || pos.castling != 0 {
        return None;
    }
    let pieces = pos.occ[2].count_ones();
    if pieces > max_p {
        return None;
    }
    let tb = TB.read().ok()?.clone()?;
    let chess_pos = to_shakmaty(pos)?;
    let (shak_mv, after_dtz) = tb.best_move(&chess_pos).ok()??;
    TB_HITS.fetch_add(1, Ordering::Relaxed);

    let mode = if pos.chess960 {
        CastlingMode::Chess960
    } else {
        CastlingMode::Standard
    };
    let uci_str = UciMove::from_move(shak_mv, mode).to_string();
    let mv = pos.parse_uci_move(&uci_str)?;

    // `tb.best_move()` returns the DTZ of the *successor* position from the
    // opponent's perspective, so negate it to get our root-perspective DTZ.
    let raw_dtz = -after_dtz.ignore_rounding().0;
    let r50 = rule50();
    let mut after_pos = chess_pos;
    after_pos.play_unchecked(shak_mv);
    let next_halfmove = if shak_mv.is_zeroing() {
        0
    } else {
        pos.halfmove as i32 + 1
    };
    let wdl = if after_pos.is_checkmate() {
        TbWdl::Win
    } else if raw_dtz > 0 {
        if r50 && raw_dtz + next_halfmove > 100 {
            TbWdl::Draw
        } else {
            TbWdl::Win
        }
    } else if raw_dtz < 0 {
        if r50 && -raw_dtz + next_halfmove > 100 {
            TbWdl::Draw
        } else {
            TbWdl::Loss
        }
    } else {
        TbWdl::Draw
    };

    Some(RootProbe {
        best_move: mv,
        wdl,
        dtz: raw_dtz,
    })
}

/// Filter root moves to only WDL-preserving moves when DTZ tables are missing
/// (WDL-only fallback).
pub fn filter_root_wdl(pos: &Position, legal_moves: &[Move]) -> Option<Vec<Move>> {
    let max_p = max_pieces().min(probe_limit());
    if max_p < 3 || pos.castling != 0 || legal_moves.is_empty() {
        return None;
    }
    let pieces = pos.occ[2].count_ones();
    if pieces > max_p {
        return None;
    }
    let tb = TB.read().ok()?.clone()?;
    let chess_pos = to_shakmaty(pos)?;
    let root_wdl = tb.probe_wdl(&chess_pos).ok()?;
    TB_HITS.fetch_add(1, Ordering::Relaxed);

    let r50 = rule50();
    let rank = |w: AmbiguousWdl| -> i32 {
        match w {
            AmbiguousWdl::Win => 2,
            AmbiguousWdl::CursedWin | AmbiguousWdl::MaybeWin => if r50 { 0 } else { 1 },
            AmbiguousWdl::Draw => 0,
            AmbiguousWdl::BlessedLoss | AmbiguousWdl::MaybeLoss => if r50 { 0 } else { -1 },
            AmbiguousWdl::Loss => -2,
        }
    };
    let target_rank = rank(root_wdl);

    let mut kept = Vec::new();
    let mut best_child_rank = i32::MIN;
    let mut scored: Vec<(Move, i32)> = Vec::with_capacity(legal_moves.len());
    let mut child = pos.clone();
    for &m in legal_moves {
        child.make_move(m);
        if let Some(cp) = to_shakmaty(&child) {
            if let Ok(cw) = tb.probe_wdl(&cp) {
                TB_HITS.fetch_add(1, Ordering::Relaxed);
                let my_rank = -rank(cw);
                if my_rank > best_child_rank {
                    best_child_rank = my_rank;
                }
                scored.push((m, my_rank));
            }
        }
        child.unmake_move(m);
    }
    if scored.is_empty() {
        return None;
    }
    let thresh = target_rank.min(best_child_rank);
    for (m, r) in scored {
        if r >= thresh {
            kept.push(m);
        }
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syzygy_defaults_and_position_conversion() {
        set_probe_depth(2);
        assert_eq!(probe_depth(), 2);
        set_probe_depth(1);
        set_probe_limit(6);
        assert_eq!(probe_limit(), 6);
        set_probe_limit(7);
        set_rule50(false);
        assert!(!rule50());
        set_rule50(true);

        // Standard and endgame positions convert cleanly to shakmaty::Chess.
        let p1 = Position::startpos();
        assert!(to_shakmaty(&p1).is_some());
        let p2 = Position::from_fen("8/8/8/8/3k4/8/3P4/3K4 w - - 0 1");
        assert!(to_shakmaty(&p2).is_some());

        // Unloading / empty path leaves max_pieces == 0.
        assert_eq!(load_paths("<empty>").unwrap(), (0, 0));
        assert_eq!(max_pieces(), 0);
    }
}

//! Tracks pending GPU commits' owed memory value writes and fence signals.
//!
//! Payments are appended in commit order and retired one at a time once the
//! GPU finishes each commit. Waiters can query `says_of(&wait)` to see whether
//! an already-committed write is known to satisfy the wait without stalling the
//! CPU between a writer and its reader.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

impl Comparison {
    pub(crate) const fn of_number(number: u32) -> Option<Self> {
        Some(match number {
            1 => Self::Never,
            2 => Self::Less,
            3 => Self::Equal,
            4 => Self::LessOrEqual,
            5 => Self::Greater,
            6 => Self::NotEqual,
            7 => Self::GreaterOrEqual,
            8 => Self::Always,
            _ => return None,
        })
    }

    pub(crate) const fn holds(self, value: u64, reference: u64) -> bool {
        match self {
            Self::Never => false,
            Self::Less => value < reference,
            Self::Equal => value == reference,
            Self::LessOrEqual => value <= reference,
            Self::Greater => value > reference,
            Self::NotEqual => value != reference,
            Self::GreaterOrEqual => value >= reference,
            Self::Always => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValueSize {
    FourBytes,
    EightBytes,
}

impl ValueSize {
    pub(crate) const fn byte_count(self) -> u64 {
        match self {
            Self::FourBytes => 4,
            Self::EightBytes => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValuePlace {
    pub address: u64,
    pub size: ValueSize,
}

impl ValuePlace {
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        self.address < other.address.saturating_add(other.size.byte_count())
            && other.address < self.address.saturating_add(self.size.byte_count())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWait {
    pub place: ValuePlace,
    pub comparison: Comparison,
    pub mask: u64,
    pub reference: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWrite {
    pub place: ValuePlace,
    pub value: Option<u64>,
}

impl ValueWrite {
    pub(crate) const fn is_known_to_meet(self, wait: &ValueWait) -> bool {
        if self.place.address != wait.place.address
            || self.place.size.byte_count() != wait.place.size.byte_count()
        {
            return false;
        }
        let Some(v) = self.value else { return false };
        wait.comparison.holds(v & wait.mask, wait.reference & wait.mask)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CommitNumber(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Payment {
    Value(ValueWrite),
    Fence { fence: Fence, value: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaidByCommitted {
    Nothing,
    Holds,
    NotYet,
}

#[derive(Default)]
pub(crate) struct Owed {
    payments: VecDeque<(CommitNumber, Payment)>,
}

impl Owed {
    pub(crate) fn owe(&mut self, commit: CommitNumber, payment: Payment) {
        debug_assert!(
            self.payments.back().is_none_or(|(last, _)| *last <= commit),
            "commits must be ordered"
        );
        self.payments.push_back((commit, payment));
    }

    pub(crate) fn next_due(&self, finished: CommitNumber) -> Option<Payment> {
        self.payments
            .front()
            .filter(|(commit, _)| *commit <= finished)
            .map(|(_, payment)| *payment)
    }

    pub(crate) fn paid(&mut self) {
        self.payments.pop_front();
    }

    pub(crate) fn says_of(&self, wait: &ValueWait) -> SaidByCommitted {
        let last_write = self.payments.iter().rev().find_map(|(_, payment)| match payment {
            Payment::Value(write) if write.place.overlaps(wait.place) => Some(write),
            _ => None,
        });
        match last_write {
            None => SaidByCommitted::Nothing,
            Some(write) if write.is_known_to_meet(wait) => SaidByCommitted::Holds,
            Some(_) => SaidByCommitted::NotYet,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(address: u64, size: ValueSize) -> ValuePlace {
        ValuePlace { address, size }
    }

    #[test]
    fn committed_writes_answer_waits_in_commit_order() {
        let mut owed = Owed::default();
        let p = place(0x1000, ValueSize::FourBytes);
        let wait = ValueWait {
            place: p,
            comparison: Comparison::GreaterOrEqual,
            mask: u32::MAX as u64,
            reference: 5,
        };
        assert_eq!(owed.says_of(&wait), SaidByCommitted::Nothing);

        owed.owe(CommitNumber(1), Payment::Value(ValueWrite { place: p, value: Some(3) }));
        assert_eq!(owed.says_of(&wait), SaidByCommitted::NotYet);

        owed.owe(CommitNumber(2), Payment::Value(ValueWrite { place: p, value: Some(7) }));
        assert_eq!(owed.says_of(&wait), SaidByCommitted::Holds);

        assert_eq!(
            owed.next_due(CommitNumber(1)),
            Some(Payment::Value(ValueWrite { place: p, value: Some(3) }))
        );
        owed.paid();
        assert_eq!(owed.next_due(CommitNumber(1)), None);
        assert_eq!(owed.says_of(&wait), SaidByCommitted::Holds);
        assert!(owed.next_due(CommitNumber(2)).is_some());
        owed.paid();
        assert_eq!(owed.says_of(&wait), SaidByCommitted::Nothing);
    }

    #[test]
    fn partial_overlap_or_unknown_value_returns_not_yet() {
        let mut owed = Owed::default();
        let p8 = place(0x2000, ValueSize::EightBytes);
        let p4 = place(0x2004, ValueSize::FourBytes);
        let wait = ValueWait {
            place: p4,
            comparison: Comparison::Equal,
            mask: u32::MAX as u64,
            reference: 1,
        };
        owed.owe(CommitNumber(1), Payment::Value(ValueWrite { place: p8, value: Some(1) }));
        assert_eq!(owed.says_of(&wait), SaidByCommitted::NotYet);
        assert_eq!(Comparison::of_number(3), Some(Comparison::Equal));
        assert_eq!(Comparison::of_number(9), None);
    }
}

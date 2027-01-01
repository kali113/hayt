//! Which addresses a title may reach: loopback only, as on a console without a network cable. The one rule for
//! every host that gives the title sockets.

use std::net::IpAddr;

/// 127.0.0.0/8 and `::1`, IPv4-mapped forms included. Multicast and broadcast are not.
#[must_use]
pub fn loopback(ip: IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

/// `localhost` or a loopback literal (bracketed IPv6 too).
#[must_use]
pub fn loopback_name(name: &str) -> bool {
    let bare = name.trim_start_matches('[').trim_end_matches(']');
    bare.eq_ignore_ascii_case("localhost") || bare.parse().is_ok_and(loopback)
}

/// The loopback address a bind to all interfaces is narrowed to; `None` for any other address.
#[must_use]
pub fn narrowed_bind(ip: IpAddr) -> Option<IpAddr> {
    match ip {
        IpAddr::V4(a) if a.is_unspecified() => Some(std::net::Ipv4Addr::LOCALHOST.into()),
        IpAddr::V6(a) if a.is_unspecified() => Some(std::net::Ipv6Addr::LOCALHOST.into()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loopback_is_reachable() {
        for yes in ["127.0.0.1", "127.9.9.9", "::1", "::ffff:127.0.0.1"] {
            assert!(loopback(yes.parse().unwrap()), "{yes}");
        }
        for no in ["0.0.0.0", "::", "192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1", "224.0.0.1", "255.255.255.255"] {
            assert!(!loopback(no.parse().unwrap()), "{no}");
        }
        assert!(loopback_name("LocalHost") && loopback_name("[::1]") && !loopback_name("example.invalid"));
        assert_eq!(narrowed_bind("0.0.0.0".parse().unwrap()), Some("127.0.0.1".parse().unwrap()));
        assert_eq!(narrowed_bind("::".parse().unwrap()), Some("::1".parse().unwrap()));
        assert_eq!(narrowed_bind("192.0.2.1".parse().unwrap()), None);
    }
}

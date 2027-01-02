//! The visible window caption: the window name followed by our statistics.




#[cfg(test)]
mod tests {
    use super::with_stats;

    fn text(wide: &[u16]) -> String {
        String::from_utf16_lossy(wide)
    }

    #[test]
    fn hayt_appears_once_across_presenter_changes() {
        let title = crate::window_title();
        let base: Vec<_> = title.encode_utf16().collect();
        let first = with_stats(&base, "30 fps 33.3 ms/frame 100 draws/frame");
        assert_eq!(
            text(&first),
            format!("{title} | 30 fps 33.3 ms/frame 100 draws/frame")
        );
        let next = with_stats(&first, "60 fps 16.7 ms/frame 200 draws/frame");
        assert_eq!(
            text(&next),
            format!("{title} | 60 fps 16.7 ms/frame 200 draws/frame")
        );
    }

    #[test]
    fn statistics_replace_the_previous_suffix_and_preserve_the_base_title() {
        let base = "Synthetic base | Hayt base | window";
        let mut caption: Vec<u16> = base.encode_utf16().collect();

        caption = with_stats(&caption, "0 fps 2973.1 ms/frame 4456 draws/frame");
        assert_eq!(
            text(&caption),
            "Synthetic base | Hayt base | window | Hayt 0 fps 2973.1 ms/frame 4456 draws/frame"
        );

        // A replacement presenter reads the caption left by the previous one.
        caption = with_stats(&caption, "1 fps 1425.4 ms/frame 4715 draws/frame");
        assert_eq!(
            text(&caption),
            "Synthetic base | Hayt base | window | Hayt 1 fps 1425.4 ms/frame 4715 draws/frame"
        );
    }
}

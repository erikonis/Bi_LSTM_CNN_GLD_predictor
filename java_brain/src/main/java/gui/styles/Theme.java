package gui.styles;

import javafx.scene.paint.Color;

/** The colours of the light and the dark appearance. The style sheet and the chart both take them from here. */
public enum Theme {
    LIGHT("#eef0ef", "#ffffff", "#1a2023", "#5a656a", "#d8dddc", "#8f6400", "#d9a21b", "#17735a", "#b23a2a"),
    DARK("#121618", "#1b2124", "#e8ecea", "#9ba7ac", "#313a3e", "#e2b341", "#e2b341", "#4fbb95", "#ee8069");

    private final String page, panel, ink, muted, line, accent, band, up, down;

    Theme(String page, String panel, String ink, String muted, String line, String accent, String band, String up,
            String down) {
        this.page = page;
        this.panel = panel;
        this.ink = ink;
        this.muted = muted;
        this.line = line;
        this.accent = accent;
        this.band = band;
        this.up = up;
        this.down = down;
    }

    /** Definitions for the style sheet, set on the outermost element of the window. */
    public String css() {
        return "page: " + page + "; panel: " + panel + "; ink: " + ink + "; muted: " + muted + "; line: " + line
                + "; accent: " + accent + "; up: " + up + "; down: " + down
                + "; -fx-base: " + panel + "; -fx-accent: " + accent + ";";
    }

    public Color panel() { return Color.web(panel); }
    public Color ink() { return Color.web(ink); }
    public Color muted() { return Color.web(muted); }
    public Color line() { return Color.web(line); }
    public Color accent() { return Color.web(accent); }
    public Color band() { return Color.web(band); }
    public Color up() { return Color.web(up); }
    public Color down() { return Color.web(down); }
}

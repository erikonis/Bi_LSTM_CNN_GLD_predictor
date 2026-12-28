package gui.live;

import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import gui.styles.Theme;
import javafx.geometry.VPos;
import javafx.scene.canvas.Canvas;
import javafx.scene.canvas.GraphicsContext;
import javafx.scene.input.MouseEvent;
import javafx.scene.layout.Region;
import javafx.scene.paint.Color;
import javafx.scene.text.Font;
import javafx.scene.text.TextAlignment;

/**
 * Candles of a market with the forecast to the right of them. The wheel changes the number of days, and dragging moves
 * them. A candle is hollow if the price rose and filled if it fell, so that it can be read without colours.
 */
public class PriceChart extends Region {
    private static final DateTimeFormatter DAY = DateTimeFormatter.ofPattern("d MMM", Locale.ENGLISH);
    private static final DateTimeFormatter LONG_DAY = DateTimeFormatter.ofPattern("EEE d MMM yyyy", Locale.ENGLISH);
    private static final double RIGHT = 74, BOTTOM = 26, TOP = 12, VOLUME = 0.14;
    private static final int LEAST_DAYS = 10;

    private final Canvas canvas = new Canvas();
    private final GraphicsContext g = canvas.getGraphicsContext2D();
    private Theme theme = Theme.LIGHT;
    private Market market;
    private boolean oneDay, showPast;
    private Runnable zoomed = () -> { };
    private int days = 63, moved;
    private double mouseX = -1, mouseY, dragX;
    private int movedBefore;

    // The area and scale of the last drawing
    private double width, height, slot, lowest, highest;

    public PriceChart() {
        getChildren().add(canvas);
        setMinSize(320, 220);
        setFocusTraversable(true);
        setAccessibleText("Price chart with forecast");
        addEventHandler(MouseEvent.MOUSE_MOVED, e -> pointer(e.getX(), e.getY()));
        addEventHandler(MouseEvent.MOUSE_EXITED, e -> pointer(-1, 0));
        addEventHandler(MouseEvent.MOUSE_PRESSED, e -> {
            dragX = e.getX();
            movedBefore = moved;
        });
        addEventHandler(MouseEvent.MOUSE_DRAGGED, e -> {
            if (!oneDay && market != null) {
                moved = clamp(movedBefore + (int) Math.round((e.getX() - dragX) / slot), 0,
                        Math.max(0, market.daily().size() - days));
            }
            pointer(e.getX(), e.getY());
        });
        setOnScroll(e -> {
            if (!oneDay && market != null && e.getDeltaY() != 0) {
                setDays((int) Math.round(days * (e.getDeltaY() > 0 ? 0.85 : 1.18)) + (e.getDeltaY() > 0 ? 0 : 1));
                zoomed.run();
            }
            e.consume();
        });
    }

    public void setMarket(Market market) {
        if (this.market == null || !this.market.symbol().equals(market.symbol())) {
            moved = 0;
        }
        this.market = market;
        draw();
    }

    /** Show nothing until the prices of another market arrive. */
    public void clear() {
        market = null;
        moved = 0;
        draw();
    }

    public void setTheme(Theme theme) {
        this.theme = theme;
        draw();
    }

    /** @param action runs when the wheel has changed the number of days */
    public void setOnZoom(Runnable action) {
        zoomed = action;
    }

    public void setShowPast(boolean show) {
        showPast = show;
        draw();
    }

    /** Show the running or last trading day in steps of five minutes. */
    public void showOneDay() {
        oneDay = true;
        draw();
    }

    public void showDays(int count) {
        oneDay = false;
        moved = 0;
        setDays(count);
    }

    private void setDays(int count) {
        days = clamp(count, LEAST_DAYS, market == null ? count : Math.max(LEAST_DAYS, market.daily().size()));
        moved = market == null ? 0 : clamp(moved, 0, Math.max(0, market.daily().size() - days));
        draw();
    }

    private void pointer(double x, double y) {
        mouseX = x;
        mouseY = y;
        draw();
    }

    @Override
    protected void layoutChildren() {
        canvas.setWidth(getWidth());
        canvas.setHeight(getHeight());
        draw();
    }

    private void draw() {
        double w = getWidth(), h = getHeight();
        g.clearRect(0, 0, w, h);
        width = w - RIGHT;
        height = h - BOTTOM;
        if (market == null || width < 50 || height < 50) {
            return;
        }
        g.setFont(Font.font(12));
        if (oneDay && market.session() != null) {
            drawSession();
        } else {
            drawDays();
        }
    }

    // ---- several days

    private void drawDays() {
        List<Market.Candle> all = market.daily();
        int end = all.size() - moved, start = Math.max(0, end - days);
        List<Market.Candle> shown = all.subList(start, end);
        Market.Forecast forecast = moved == 0 ? market.forecast() : null;

        // The forecast starts at the last completed day. The candle of a running day lies over its first day.
        int origin = market.running() ? shown.size() - 2 : shown.size() - 1;
        int slots = Math.max(shown.size(), forecast == null ? 0 : origin + 1 + forecast.days().size());
        slot = width / (slots + 0.5);
        List<Market.Range> past = new ArrayList<>();
        for (Market.Candle candle : shown) {
            past.add(showPast ? market.rangeFor(LocalDate.parse(candle.time())) : null);
        }

        scale(shown);
        past.forEach(this::include);
        if (forecast != null) {
            forecast.days().forEach(this::include);
        }
        pad();
        grid();
        dayLabels(shown, forecast, origin);
        volume(shown);
        g.setFill(alpha(theme.band(), 0.28));
        for (int i = 0; i < shown.size(); i++) {
            Market.Range range = past.get(i);
            if (range != null && !(market.running() && moved == 0 && i == shown.size() - 1)) {
                g.fillRect(x(i) - slot / 2, y(range.high()), slot, y(range.low()) - y(range.high()));
            }
        }
        if (forecast != null) {
            double[] xs = new double[forecast.days().size() + 1];
            for (int i = 0; i < xs.length; i++) {
                xs[i] = x(origin + i);
            }
            cone(xs, forecast.close(), forecast.days());
        }
        candles(shown);
        if (moved == 0) {
            lastPrice();
        }
        int hovered = (int) Math.floor(mouseX / slot);
        if (mouseX >= 0 && mouseX < width && hovered < slots) {
            crosshair(x(hovered));
            List<String> lines = new ArrayList<>();
            Market.Range range = null;
            if (hovered < shown.size()) {
                Market.Candle candle = shown.get(hovered);
                LocalDate day = LocalDate.parse(candle.time());
                lines.add(LONG_DAY.format(day));
                describe(candle, lines);
                range = market.rangeFor(day);
            } else if (forecast != null) {
                range = forecast.days().get(hovered - origin - 1);
                lines.add(LONG_DAY.format(range.day()));
            }
            if (range != null) {
                lines.add("Forecast  " + Market.format(range.low()) + " to " + Market.format(range.high()));
            }
            box(x(hovered), lines);
        }
    }

    private void dayLabels(List<Market.Candle> shown, Market.Forecast forecast, int origin) {
        g.setFill(theme.muted());
        g.setTextAlign(TextAlignment.CENTER);
        g.setTextBaseline(VPos.TOP);
        int count = Math.max(shown.size(), forecast == null ? 0 : origin + 1 + forecast.days().size());
        int step = Math.max(1, (int) Math.ceil(74 / slot));
        for (int i = count - 1; i >= 0; i -= step) {
            LocalDate day = i < shown.size() ? LocalDate.parse(shown.get(i).time())
                    : forecast.days().get(i - origin - 1).day();
            if (x(i) > 24 && x(i) < width - 16) {
                g.fillText(DAY.format(day), x(i), height + 7);
            }
        }
    }

    // ---- one day

    private void drawSession() {
        Market.Session session = market.session();
        List<Market.Candle> shown = session.prices();
        int slots = Math.max(session.slots(), shown.size());
        slot = width / (slots + 0.5);
        Market.Range range = market.rangeFor(session.date());
        double before = closeBefore(session.date());
        scale(shown);
        include(range);
        if (range != null) {
            lowest = Math.min(lowest, before);
            highest = Math.max(highest, before);
        }
        pad();
        grid();
        g.setFill(theme.muted());
        g.setTextAlign(TextAlignment.CENTER);
        g.setTextBaseline(VPos.TOP);
        int step = Math.max(1, (int) Math.ceil(74 / slot));
        for (int i = 0; i < shown.size(); i += step) {
            if (x(i) > 16) {
                g.fillText(shown.get(i).time(), x(i), height + 7);
            }
        }
        volume(shown);
        if (range != null) {
            // The spread grows with the square root of the time
            double[] xs = new double[25];
            List<Market.Range> ranges = new ArrayList<>();
            for (int i = 0; i < xs.length; i++) {
                double spread = i / (xs.length - 1.0), time = spread * spread;
                double middle = before + (range.middle() - before) * time;
                xs[i] = x(slots - 1) * time;
                if (i > 0) {
                    ranges.add(new Market.Range(range.day(), middle - (range.middle() - range.low()) * spread, middle,
                            middle + (range.high() - range.middle()) * spread));
                }
            }
            cone(xs, before, ranges);
        }
        candles(shown);
        lastPrice();
        int hovered = (int) Math.floor(mouseX / slot);
        if (mouseX >= 0 && hovered < shown.size()) {
            crosshair(x(hovered));
            List<String> lines = new ArrayList<>();
            lines.add(DAY.format(session.date()) + ", " + shown.get(hovered).time());
            describe(shown.get(hovered), lines);
            if (range != null) {
                lines.add("Forecast for the close  " + Market.format(range.low()) + " to "
                        + Market.format(range.high()));
            }
            box(x(hovered), lines);
        }
    }

    private double closeBefore(LocalDate day) {
        double close = market.daily().get(0).open();
        for (Market.Candle candle : market.daily()) {
            if (!LocalDate.parse(candle.time()).isBefore(day)) {
                break;
            }
            close = candle.close();
        }
        return close;
    }

    // ---- parts

    private void scale(List<Market.Candle> shown) {
        lowest = shown.stream().mapToDouble(Market.Candle::low).min().orElse(0);
        highest = shown.stream().mapToDouble(Market.Candle::high).max().orElse(1);
    }

    private void include(Market.Range range) {
        if (range != null) {
            lowest = Math.min(lowest, range.low());
            highest = Math.max(highest, range.high());
        }
    }

    private void pad() {
        double space = Math.max((highest - lowest) * 0.05, highest * 1e-4);
        lowest -= space;
        highest += space;
    }

    private double x(int index) {
        return (index + 0.5) * slot;
    }

    private double y(double price) {
        double bottom = height * (1 - VOLUME);
        return TOP + (highest - price) / (highest - lowest) * (bottom - TOP);
    }

    private void grid() {
        double raw = (highest - lowest) / Math.max(2, height / 70), power = Math.pow(10, Math.floor(Math.log10(raw)));
        double step = power * (raw / power < 1.5 ? 1 : raw / power < 3.5 ? 2 : raw / power < 7.5 ? 5 : 10);
        g.setLineWidth(1);
        g.setTextAlign(TextAlignment.LEFT);
        g.setTextBaseline(VPos.CENTER);
        for (double price = Math.ceil(lowest / step) * step; price < highest; price += step) {
            double line = Math.round(y(price)) + 0.5;
            g.setStroke(theme.line());
            g.strokeLine(0, line, width, line);
            if (moved > 0 || Math.abs(line - y(market.price())) > 16) { // room for the last price
                g.setFill(theme.muted());
                g.fillText(Market.format(price), width + 8, line);
            }
        }
    }

    private void volume(List<Market.Candle> shown) {
        double most = shown.stream().mapToDouble(Market.Candle::volume).max().orElse(0);
        if (most <= 0) {
            return;
        }
        g.setFill(alpha(theme.muted(), 0.35));
        for (int i = 0; i < shown.size(); i++) {
            double bar = shown.get(i).volume() / most * height * VOLUME * 0.85;
            g.fillRect(x(i) - body() / 2, height - bar, body(), bar);
        }
    }

    private double body() {
        return Math.max(1, Math.min(14, slot * 0.68));
    }

    private void candles(List<Market.Candle> shown) {
        double body = body();
        g.setLineWidth(1);
        for (int i = 0; i < shown.size(); i++) {
            Market.Candle candle = shown.get(i);
            boolean rose = candle.close() >= candle.open();
            double x = Math.round(x(i)) + 0.5, top = y(Math.max(candle.open(), candle.close()));
            double size = Math.max(1, y(Math.min(candle.open(), candle.close())) - top);
            g.setStroke(rose ? theme.up() : theme.down());
            g.setFill(rose ? theme.panel() : theme.down());
            g.strokeLine(x, y(candle.high()), x, y(candle.low()));
            if (body >= 3) {
                g.fillRect(x - body / 2, top, body, size);
                g.strokeRect(x - body / 2, top, body, size);
            }
        }
    }

    private void cone(double[] xs, double close, List<Market.Range> ranges) {
        int count = xs.length;
        double[] outlineX = new double[2 * count - 1], outlineY = new double[2 * count - 1];
        double[] middle = new double[count];
        middle[0] = y(close);
        outlineX[0] = xs[0];
        outlineY[0] = y(close);
        for (int i = 1; i < count; i++) {
            Market.Range range = ranges.get(i - 1);
            outlineX[i] = xs[i];
            outlineY[i] = y(range.high());
            outlineX[2 * count - 1 - i] = xs[i];
            outlineY[2 * count - 1 - i] = y(range.low());
            middle[i] = y(range.middle());
        }
        g.setFill(alpha(theme.band(), 0.28));
        g.fillPolygon(outlineX, outlineY, outlineX.length);
        g.setStroke(theme.accent());
        g.setLineWidth(1);
        for (int i = 1; i < count - 1; i++) {
            g.strokeLine(outlineX[i], outlineY[i], outlineX[i + 1], outlineY[i + 1]);
            g.strokeLine(outlineX[2 * count - 1 - i], outlineY[2 * count - 1 - i], outlineX[2 * count - 2 - i],
                    outlineY[2 * count - 2 - i]);
        }
        g.strokeLine(outlineX[0], outlineY[0], outlineX[1], outlineY[1]);
        g.strokeLine(outlineX[0], outlineY[0], outlineX[2 * count - 2], outlineY[2 * count - 2]);
        g.setLineWidth(2);
        g.setLineDashes(6, 5);
        g.strokePolyline(xs, middle, count);
        g.setLineDashes();
    }

    private void lastPrice() {
        double line = Math.round(y(market.price())) + 0.5;
        g.setStroke(theme.ink());
        g.setLineWidth(1);
        g.setLineDashes(2, 3);
        g.strokeLine(0, line, width, line);
        g.setLineDashes();
        tag(line, market.price(), theme.ink());
    }

    private void tag(double y, double price, Color colour) {
        g.setFill(colour);
        g.fillRoundRect(width + 3, y - 10, RIGHT - 5, 20, 5, 5);
        g.setFill(theme.panel());
        g.setTextAlign(TextAlignment.LEFT);
        g.setTextBaseline(VPos.CENTER);
        g.fillText(Market.format(price), width + 8, y);
    }

    private void crosshair(double x) {
        g.setStroke(theme.muted());
        g.setLineWidth(1);
        g.strokeLine(Math.round(x) + 0.5, 0, Math.round(x) + 0.5, height);
        double bottom = height * (1 - VOLUME);
        if (mouseY > TOP && mouseY < bottom) {
            g.strokeLine(0, Math.round(mouseY) + 0.5, width, Math.round(mouseY) + 0.5);
            tag(mouseY, highest - (mouseY - TOP) / (bottom - TOP) * (highest - lowest), theme.muted());
        }
    }

    private static void describe(Market.Candle candle, List<String> lines) {
        lines.add("Open  " + Market.format(candle.open()) + "   High  " + Market.format(candle.high()));
        lines.add("Low  " + Market.format(candle.low()) + "   Close  " + Market.format(candle.close()));
        if (candle.volume() > 0) {
            lines.add("Volume  " + String.format("%,.0f", candle.volume()));
        }
    }

    private void box(double x, List<String> lines) {
        double boxWidth = 0;
        for (String line : lines) {
            javafx.scene.text.Text text = new javafx.scene.text.Text(line);
            text.setFont(g.getFont());
            boxWidth = Math.max(boxWidth, text.getLayoutBounds().getWidth());
        }
        boxWidth += 20;
        double boxHeight = lines.size() * 18 + 12;
        double left = x + 14 + boxWidth < width ? x + 14 : x - 14 - boxWidth;
        g.setFill(theme.panel());
        g.fillRoundRect(left, TOP, boxWidth, boxHeight, 6, 6);
        g.setStroke(theme.line());
        g.strokeRoundRect(left, TOP, boxWidth, boxHeight, 6, 6);
        g.setTextAlign(TextAlignment.LEFT);
        g.setTextBaseline(VPos.TOP);
        for (int i = 0; i < lines.size(); i++) {
            g.setFill(i == 0 ? theme.ink() : theme.muted());
            g.fillText(lines.get(i), left + 10, TOP + 7 + i * 18);
        }
    }

    private static Color alpha(Color colour, double opacity) {
        return Color.color(colour.getRed(), colour.getGreen(), colour.getBlue(), opacity);
    }

    private static int clamp(int value, int least, int most) {
        return Math.max(least, Math.min(most, value));
    }
}

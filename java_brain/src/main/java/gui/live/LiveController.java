package gui.live;

import java.time.Duration;
import java.time.Instant;
import java.time.LocalDate;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;
import java.util.prefs.Preferences;

import com.fasterxml.jackson.databind.JsonNode;

import control.PythonComms;
import javafx.animation.Animation;
import javafx.animation.KeyFrame;
import javafx.animation.PauseTransition;
import javafx.animation.Timeline;
import javafx.application.HostServices;
import javafx.application.Platform;
import javafx.geometry.Pos;
import javafx.geometry.Side;
import javafx.scene.control.Button;
import javafx.scene.control.ContextMenu;
import javafx.scene.control.CustomMenuItem;
import javafx.scene.control.Hyperlink;
import javafx.scene.control.Label;
import javafx.scene.control.ToggleButton;
import javafx.scene.input.KeyCode;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Region;
import javafx.scene.layout.VBox;

/** Fetches prices, forecasts and headlines, repeats this every 30 seconds, and keeps the list of markets. */
public class LiveController {
    private static final int SECONDS = 30;
    private static final String FIRST_MARKETS = "GLD,SLV,SPY,BTC-USD,AAPL";
    private static final DateTimeFormatter DAY = DateTimeFormatter.ofPattern("EEE d MMM", Locale.ENGLISH);
    private static final DateTimeFormatter TIME = DateTimeFormatter.ofPattern("HH:mm");

    private final LiveView view;
    private final VBox list;
    private final PythonComms python;
    private final HostServices browser;
    private final Preferences stored = Preferences.userNodeForPackage(LiveController.class);
    private final List<String> watched;
    private final ExecutorService background = Executors.newCachedThreadPool(task -> {
        Thread thread = new Thread(task, "live");
        thread.setDaemon(true);
        return thread;
    });
    private final ContextMenu found = new ContextMenu();
    private final PauseTransition typed = new PauseTransition(javafx.util.Duration.millis(300));
    private String symbol;
    private Market market;
    private JsonNode quotes;
    private boolean loading;

    /** @param list the place for the watched markets */
    public LiveController(LiveView view, VBox list, PythonComms python, HostServices browser) {
        this.view = view;
        this.list = list;
        this.python = python;
        this.browser = browser;
        watched = new ArrayList<>(List.of(stored.get("markets", FIRST_MARKETS).split(",")));
        watched.removeIf(String::isBlank);
        symbol = stored.get("market", "GLD");

        period("1M", 21);
        period("3M", 63).setSelected(true);
        period("6M", 126);
        period("1Y", 252);
        period("2Y", 520);
        view.oneDay.setOnAction(e -> {
            view.oneDay.setSelected(true);
            view.chart.showOneDay();
        });
        view.past.setOnAction(e -> view.chart.setShowPast(view.past.isSelected()));
        view.chart.setOnZoom(() -> view.periods.selectToggle(null));
        view.refresh.setOnAction(e -> refresh());
        view.watch.setOnAction(e -> toggleWatched());
        view.search.textProperty().addListener((o, before, text) -> typed.playFromStart());
        view.search.setOnKeyPressed(e -> {
            if (e.getCode() == KeyCode.ENTER && !view.search.getText().isBlank()) {
                openFirst(view.search.getText().strip());
            }
        });
        typed.setOnFinished(e -> search(view.search.getText().strip()));
        view.watch.setVisible(false);
        view.holding.setText(stored.get("holding", "1000"));
        view.holding.textProperty().addListener((o, before, text) -> {
            stored.put("holding", text.strip());
            showHolding();
        });
        showList();

        Timeline timer = new Timeline(new KeyFrame(javafx.util.Duration.seconds(SECONDS), e -> refresh()));
        timer.setCycleCount(Animation.INDEFINITE);
        timer.play();
        refresh();
        loadHeadlines();
    }

    private ToggleButton period(String label, int days) {
        ToggleButton button = new ToggleButton(label);
        button.setToggleGroup(view.periods);
        button.setMinWidth(Region.USE_PREF_SIZE);
        button.setOnAction(e -> {
            button.setSelected(true); // a second click must not switch it off
            view.chart.showDays(days);
        });
        view.periodButtons.getChildren().add(button);
        return button;
    }

    /** Change to another market. */
    public void show(String symbol) {
        found.hide();
        typed.stop();
        view.search.clear();
        typed.stop();
        if (symbol.equals(this.symbol) && market != null) {
            return;
        }
        this.symbol = symbol;
        market = null;
        view.chart.clear();
        view.name.setText(symbol);
        view.about.setText("");
        view.price.setText("");
        view.change.setText("");
        view.state.setText("");
        view.check.setText("");
        view.forecast.getChildren().clear();
        showHolding();
        view.watch.setVisible(false);
        view.message.setText("Loading " + symbol + "...");
        view.message.setVisible(true);
        loading = false;
        refresh();
        loadHeadlines();
        showList();
    }

    private void refresh() {
        if (loading) {
            return;
        }
        loading = true;
        String asked = symbol;
        ask("live", Map.of("symbol", asked), response -> {
            if (!asked.equals(symbol)) {
                return;
            }
            loading = false;
            if (succeeded(response)) {
                market = Market.read(response);
                stored.put("market", symbol);
                showMarket();
            } else if (market == null) {
                view.message.setText(response.get("message").asText() + "\nThe next attempt follows within "
                        + SECONDS + " seconds.");
            } else {
                view.state.setText("No connection. Prices from " + TIME.withZone(ZoneId.systemDefault())
                        .format(market.time()));
            }
        });
        if (!watched.isEmpty()) {
            ask("quotes", Map.of("symbols", watched), response -> {
                if (succeeded(response)) {
                    quotes = response.get("quotes");
                    showList();
                }
            });
        }
    }

    private void ask(String action, Object data, Consumer<JsonNode> then) {
        background.submit(() -> {
            JsonNode response = python.ask(action, data);
            Platform.runLater(() -> then.accept(response));
        });
    }

    private static boolean succeeded(JsonNode response) {
        return response.path("status").asText().equals("success");
    }

    // ---- the selected market

    private void showMarket() {
        view.message.setVisible(false);
        view.chart.setMarket(market);
        view.name.setText(market.name());
        view.about.setText(String.join(", ", List.of(market.symbol(), market.exchange()))
                + (market.currency().isEmpty() ? "" : ", in " + market.currency()));
        view.price.setText(Market.format(market.price()));
        if (Double.isNaN(market.previous())) {
            view.change.setText("");
        } else {
            double difference = market.price() - market.previous();
            change(view.change, difference, String.format("%+.2f  (%+.2f%%)", difference,
                    difference / market.previous() * 100));
        }
        String time = market.time() == null ? "" : TIME.withZone(ZoneId.systemDefault()).format(market.time());
        boolean recent = market.time() != null
                && Duration.between(market.time(), Instant.now()).compareTo(Duration.ofHours(20)) < 0;
        view.state.setText(market.running() ? "Trading, price of " + time
                : "Closed, last price " + (recent ? "at " + time : "of " + DAY.withZone(ZoneId.systemDefault())
                        .format(market.time() == null ? Instant.now() : market.time())));
        showWatched();
        showForecast();
    }

    private void showForecast() {
        view.forecast.getChildren().clear();
        showHolding();
        if (market.forecast() == null) {
            view.check.setText("A forecast needs the prices of at least one year.");
            return;
        }
        view.forecast.addRow(0, LiveView.text("Day", "muted"), LiveView.text("Low", "muted"),
                LiveView.text("Expected", "muted"), LiveView.text("High", "muted"));
        int row = 1;
        for (Market.Range range : market.forecast().days()) {
            view.forecast.addRow(row++, new Label(DAY.format(range.day())), new Label(Market.format(range.low())),
                    LiveView.text(Market.format(range.middle()), "heading"), new Label(Market.format(range.high())));
        }
        String meaning = "The close is expected between low and high in 8 of 10 cases.";
        Market.Check check = market.check();
        view.check.setText(check == null ? meaning : meaning + String.format(
                "\n\nIn the last %d days, this was right for %.0f%% of the next days and %.0f%% of the closes five days"
                        + " later. The expected price missed the next close by %.2f%% on average, today's price by"
                        + " %.2f%%. The range is the forecast. Its middle says little about the direction.",
                check.days(), check.insideDay() * 100, check.insideWeek() * 100, check.error(),
                check.errorUnchanged()));
    }

    /** The range of the last day, as the value of the entered amount. */
    private void showHolding() {
        view.holdingText.setText(market == null || market.currency().isEmpty() ? "" : market.currency());
        view.worth.setText("");
        if (market == null || market.forecast() == null) {
            return;
        }
        double amount;
        try {
            amount = Double.parseDouble(view.holding.getText().replaceAll("[\\s,']", ""));
        } catch (NumberFormatException e) {
            view.worth.setText("Enter an amount, for example 1000.");
            return;
        }
        List<Market.Range> days = market.forecast().days();
        Market.Range last = days.get(days.size() - 1);
        view.worth.setText(String.format("On %s it will be worth %,.0f to %,.0f in 8 of 10 cases, and less in 1"
                + " of 10.", DAY.format(last.day()), amount * last.low() / market.price(),
                amount * last.high() / market.price()));
    }

    static void change(Label label, double difference, String text) {
        label.setText(text);
        label.getStyleClass().removeAll("up", "down");
        label.getStyleClass().add(difference >= 0 ? "up" : "down");
    }

    // ---- headlines

    private void loadHeadlines() {
        view.headlines.getChildren().setAll(LiveView.text("Loading...", "muted"));
        String asked = symbol;
        ask("headlines", Map.of("symbol", asked), response -> {
            if (!asked.equals(symbol)) {
                return;
            }
            view.headlines.getChildren().clear();
            for (JsonNode row : response.path("headlines")) {
                Hyperlink title = new Hyperlink(row.get(0).asText());
                title.setWrapText(true);
                title.setOnAction(e -> {
                    title.setVisited(false);
                    String address = row.get(3).asText();
                    if (address.startsWith("https://")) {
                        browser.showDocument(address);
                    }
                });
                view.headlines.getChildren().add(new VBox(2, title, LiveView.text(row.get(1).asText() + ", "
                        + ago(OffsetDateTime.parse(row.get(2).asText()).toInstant()), "muted")));
            }
            if (view.headlines.getChildren().isEmpty()) {
                view.headlines.getChildren().add(LiveView.text("No headlines of the last week.", "muted"));
            }
        });
    }

    private static String ago(Instant time) {
        long hours = Duration.between(time, Instant.now()).toHours();
        return hours < 1 ? "less than an hour ago" : hours < 24 ? hours + " h ago" : hours / 24 + " d ago";
    }

    // ---- search and watched markets

    private void search(String text) {
        if (text.length() < 2) {
            found.hide();
            return;
        }
        ask("search", Map.of("text", text), response -> {
            if (!text.equals(view.search.getText().strip())) {
                return;
            }
            found.getItems().clear();
            for (JsonNode row : response.path("markets")) {
                Label name = new Label(row.get(1).asText() + "  (" + row.get(0).asText() + ", " + row.get(2).asText() + ")");
                CustomMenuItem item = new CustomMenuItem(name);
                item.setOnAction(e -> show(row.get(0).asText()));
                found.getItems().add(item);
            }
            if (found.getItems().isEmpty()) {
                found.getItems().add(new CustomMenuItem(new Label("Nothing found"), false));
            }
            found.show(view.search, Side.BOTTOM, 0, 4);
        });
    }

    /** Open the market with exactly this symbol, or otherwise the best match. */
    private void openFirst(String text) {
        String typedSymbol = text.toUpperCase(Locale.ROOT);
        ask("search", Map.of("text", text), response -> {
            List<String> symbols = Market.list(response.path("markets"), row -> row.get(0).asText());
            show(symbols.isEmpty() || symbols.contains(typedSymbol) ? typedSymbol : symbols.get(0));
        });
    }

    private void toggleWatched() {
        if (!watched.remove(symbol)) {
            watched.add(symbol);
        }
        stored.put("markets", String.join(",", watched));
        showWatched();
        showList();
        refresh();
    }

    private void showWatched() {
        view.watch.setVisible(true);
        view.watch.setText(watched.contains(symbol) ? "Remove from list" : "Add to list");
    }

    private void showList() {
        list.getChildren().clear();
        for (String entry : watched) {
            Label change = new Label();
            if (quotes != null) {
                for (JsonNode quote : quotes) {
                    if (quote.get(0).asText().equals(entry)) {
                        change(change, quote.get(2).asDouble(), String.format("%s  %+.2f%%",
                                Market.format(quote.get(1).asDouble()), quote.get(2).asDouble()));
                    }
                }
            }
            HBox line = new HBox(6, new Label(entry), LiveView.space(), change);
            line.setAlignment(Pos.CENTER_LEFT);
            Button button = new Button();
            button.setGraphic(line);
            button.setAccessibleText(entry + " " + change.getText());
            button.setMaxWidth(Double.MAX_VALUE);
            line.prefWidthProperty().bind(button.widthProperty().subtract(18));
            line.setMinWidth(Region.USE_PREF_SIZE);
            button.getStyleClass().add("market");
            if (entry.equals(symbol)) {
                button.getStyleClass().add("selected");
            }
            button.setOnAction(e -> show(entry));
            list.getChildren().add(button);
        }
    }
}

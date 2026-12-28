package gui.live;

import javafx.geometry.HPos;
import javafx.geometry.Pos;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.TextField;
import javafx.scene.control.Button;
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.control.Tooltip;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.ColumnConstraints;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.Region;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;

/** The page with the current price, the chart and the forecast of a market. */
public class LiveView extends BorderPane {
    public void setTheme(gui.styles.Theme theme) {
        chart.setTheme(theme);
    }

    final TextField search = new TextField();
    final Label name = text("", "title"), about = text("", "muted"), price = text("", "price"), change = text("");
    final Label state = text("", "muted"), message = text("Starting the engine...", "muted");
    final Button watch = new Button(), refresh = new Button("Refresh");
    final PriceChart chart = new PriceChart();
    final ToggleButton oneDay = new ToggleButton("Day"), past = new ToggleButton("Past forecasts");
    final ToggleGroup periods = new ToggleGroup();
    final HBox periodButtons = new HBox(4);
    final GridPane forecast = new GridPane();
    final TextField holding = new TextField();
    final Label holdingText = text(""), worth = text(""), check = text("", "muted");
    final VBox headlines = new VBox(12);

    public LiveView() {
        search.setPromptText("Search a market, for example gold or Apple");
        search.setPrefWidth(330);
        HBox top = new HBox(10, search, space(), state, refresh);
        top.setAlignment(Pos.CENTER_LEFT);

        HBox prices = new HBox(12, price, change);
        prices.setAlignment(Pos.BASELINE_LEFT);
        VBox names = new VBox(2, name, about);
        names.setMinWidth(130);
        past.setMinWidth(Region.USE_PREF_SIZE);
        oneDay.setMinWidth(Region.USE_PREF_SIZE);
        HBox.setHgrow(names, Priority.ALWAYS);
        HBox header = new HBox(16, names, prices, watch);
        header.setAlignment(Pos.CENTER_LEFT);
        prices.setMinWidth(Region.USE_PREF_SIZE);
        watch.setMinWidth(Region.USE_PREF_SIZE);

        periodButtons.getChildren().add(oneDay);
        oneDay.setToggleGroup(periods);
        past.setTooltip(new Tooltip("The range that was expected for each day on the day before"));
        HBox controls = new HBox(4, periodButtons, space(), past);

        StackPane area = new StackPane(chart, message);
        VBox.setVgrow(area, Priority.ALWAYS);
        VBox main = new VBox(12, header, controls, area);
        main.getStyleClass().add("panel");

        for (int column = 0; column < 4; column++) {
            ColumnConstraints width = new ColumnConstraints();
            width.setHgrow(Priority.ALWAYS);
            width.setHalignment(column == 0 ? HPos.LEFT : HPos.RIGHT);
            forecast.getColumnConstraints().add(width);
        }
        forecast.setVgap(7);
        forecast.setHgap(8);
        holding.setPrefWidth(90);
        HBox amount = new HBox(8, text("If you hold"), holding, holdingText);
        amount.setAlignment(Pos.CENTER_LEFT);
        worth.setWrapText(true);
        worth.setMinHeight(Region.USE_PREF_SIZE);
        check.setWrapText(true);
        check.setMinHeight(Region.USE_PREF_SIZE);
        VBox forecastPanel = panel("Forecast of the closing price", forecast, amount, worth, check);
        ScrollPane scroll = new ScrollPane(headlines);
        scroll.setFitToWidth(true);
        scroll.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        VBox.setVgrow(scroll, Priority.ALWAYS);
        VBox news = panel("Headlines", scroll);
        VBox.setVgrow(news, Priority.ALWAYS);
        VBox side = new VBox(12, forecastPanel, news);
        side.setPrefWidth(318);
        side.setMinWidth(318);

        setTop(top);
        setCenter(main);
        setRight(side);
        BorderPane.setMargin(top, new javafx.geometry.Insets(0, 0, 12, 0));
        BorderPane.setMargin(side, new javafx.geometry.Insets(0, 0, 0, 12));
    }

    static Label text(String text, String... styles) {
        Label label = new Label(text);
        label.getStyleClass().addAll(styles);
        return label;
    }

    static Region space() {
        Region space = new Region();
        HBox.setHgrow(space, Priority.ALWAYS);
        return space;
    }

    private static VBox panel(String heading, javafx.scene.Node... content) {
        VBox panel = new VBox(10, text(heading, "heading"));
        panel.getChildren().addAll(content);
        panel.getStyleClass().add("panel");
        return panel;
    }
}

package gui.view;

import gui.live.LiveView;
import gui.styles.Theme;
import javafx.beans.binding.Bindings;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Node;
import javafx.scene.control.Button;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.ScrollPane;
import javafx.scene.control.TextField;
import javafx.scene.control.ToggleButton;
import javafx.scene.control.ToggleGroup;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.HBox;
import javafx.scene.layout.Priority;
import javafx.scene.layout.StackPane;
import javafx.scene.layout.VBox;

/**
 * The window: a rail with the pages and the watched markets on the left, and the selected page beside it. The controls
 * are public so that the controllers can read them and react to them.
 */
public class MainView extends BorderPane {
    // Rail
    public final VBox marketList = new VBox(2);
    public final Label engineState = new Label("Starting the engine...");
    public final Button btnTheme = new Button();
    private final ToggleGroup pages = new ToggleGroup();
    private final VBox pageButtons = new VBox(2);
    private final StackPane content = new StackPane();

    // Live page
    public final LiveView live = new LiveView();

    // Forecast with a stored network
    public final ComboBox<String> modelSelector = new ComboBox<>(), tickerSelector = new ComboBox<>();
    public final TextField fieldOpen = new TextField(), fieldHigh = new TextField(), fieldLow = new TextField(),
            fieldClose = new TextField(), fieldVolume = new TextField();
    public final Button btnFill = new Button("Enter the latest prices"), btnPredict = new Button("Forecast");
    public final Label output = new Label(), dayInfo = new Label();

    // Networks and data
    public final ComboBox<String> managementModelSelector = new ComboBox<>(),
            managementTickerSelector = new ComboBox<>();
    public final Button btnModelDel = new Button("Delete network"), btnTickerUpdate = new Button("Update dataset");
    public final Label managementState = new Label();

    // Training
    public final ComboBox<String> trainModelSelector = new ComboBox<>(), trainTickerSelector = new ComboBox<>(),
            trainDataSplitSelector = new ComboBox<>();
    public final TextField fieldModelName = new TextField("my_model"), fieldEpochs = new TextField("100"),
            fieldBatch = new TextField("64"), fieldLR = new TextField("0.001"), fieldDropout = new TextField("0.3"),
            fieldHidden = new TextField("64"), fieldInfo = new TextField("None");
    public final CheckBox cbEarlyStop = new CheckBox("Stop when the validation error no longer falls"),
            cbAutoFeat = new CheckBox("Select the inputs automatically");
    public final Button btnStartTrain = new Button("Train");
    public final Label trainState = new Label();

    public MainView() {
        ToggleButton first = page("Live", live);
        page("Stored networks", createForecastPage());
        page("Training", createTrainPage());
        page("Networks and data", createManagementPage());
        first.fire();

        Label brand = new Label("Financial Predictor");
        brand.getStyleClass().add("brand");
        Label markets = new Label("Markets");
        markets.getStyleClass().add("muted");
        markets.setPadding(new Insets(16, 0, 2, 8));
        engineState.getStyleClass().add("muted");
        engineState.setWrapText(true);
        engineState.setPadding(new Insets(0, 0, 4, 8));
        ScrollPane list = new ScrollPane(marketList);
        list.setFitToWidth(true);
        list.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER);
        VBox.setVgrow(list, Priority.ALWAYS);
        btnTheme.setMaxWidth(Double.MAX_VALUE);
        VBox rail = new VBox(brand, pageButtons, markets, list, engineState, btnTheme);
        rail.getStyleClass().add("rail");
        rail.setPrefWidth(214);

        content.setPadding(new Insets(14));
        setLeft(rail);
        setCenter(content);
        getStylesheets().add(getClass().getResource("/app.css").toExternalForm());
    }

    public void setTheme(Theme theme) {
        setStyle(theme.css());
        live.setTheme(theme);
        btnTheme.setText(theme == Theme.DARK ? "Light appearance" : "Dark appearance");
    }

    private ToggleButton page(String label, Node page) {
        ToggleButton button = new ToggleButton(label);
        button.setToggleGroup(pages);
        button.setMaxWidth(Double.MAX_VALUE);
        button.setOnAction(e -> {
            button.setSelected(true); // a second click must not switch it off
            content.getChildren().setAll(page);
        });
        pageButtons.getChildren().add(button);
        return button;
    }

    // ---- pages

    private Node createForecastPage() {
        GridPane prices = form();
        prices.addRow(0, new Label("Open"), fieldOpen, new Label("High"), fieldHigh);
        prices.addRow(1, new Label("Low"), fieldLow, new Label("Close"), fieldClose);
        prices.addRow(2, new Label("Volume"), fieldVolume, btnFill);
        GridPane.setColumnSpan(btnFill, 2);
        GridPane selectors = form();
        selectors.addRow(0, new Label("Network"), modelSelector, new Label("Market"), tickerSelector);
        btnPredict.getStyleClass().add("primary");
        output.getStyleClass().add("price");
        dayInfo.getStyleClass().add("muted");
        return page("Forecast with a stored network",
                "A network from the page Training predicts the next close from the prices of a day and its news. The included "
                        + "network of the project was trained with a wrong target and repeats the change of the day.",
                selectors, prices, dayInfo, btnPredict, output);
    }

    private Node createTrainPage() {
        GridPane grid = form();
        grid.addRow(0, new Label("Name"), fieldModelName, new Label("Epochs"), fieldEpochs);
        grid.addRow(1, new Label("Architecture"), trainModelSelector, new Label("Batch size"), fieldBatch);
        grid.addRow(2, new Label("Market"), trainTickerSelector, new Label("Learning rate"), fieldLR);
        grid.addRow(3, new Label("Training years"), trainDataSplitSelector, new Label("Hidden units"), fieldHidden);
        grid.addRow(4, new Label("Note"), fieldInfo, new Label("Dropout"), fieldDropout);
        btnStartTrain.getStyleClass().add("primary");
        return page("Training", "The network learns on the earlier years and is tested on the latest ones, one year at a time.",
                grid, cbEarlyStop, cbAutoFeat, btnStartTrain, trainState);
    }

    private Node createManagementPage() {
        GridPane grid = form();
        grid.addRow(0, new Label("Network"), managementModelSelector, btnModelDel);
        grid.addRow(1, new Label("Dataset"), managementTickerSelector, btnTickerUpdate);
        return page("Networks and data",
                "An update adds the prices and news since the last stored day to the dataset for the training.",
                grid, managementState);
    }

    private static Node page(String title, String description, Node... content) {
        Label heading = new Label(title), text = new Label(description);
        heading.getStyleClass().add("title");
        text.getStyleClass().add("muted");
        text.setWrapText(true);
        VBox page = new VBox(18, new VBox(4, heading, text));
        page.getChildren().addAll(content);
        for (Node node : content) {
            if (node instanceof Label label) {
                label.setWrapText(true);
                label.managedProperty().bind(Bindings.isNotEmpty(label.textProperty()));
            }
        }
        page.getStyleClass().add("panel");
        page.setAlignment(Pos.TOP_LEFT);
        page.setPadding(new Insets(20, 24, 24, 24));
        return page;
    }

    private static GridPane form() {
        GridPane grid = new GridPane();
        grid.setHgap(12);
        grid.setVgap(12);
        grid.setAlignment(Pos.CENTER_LEFT);
        grid.getChildren().addListener((javafx.collections.ListChangeListener<Node>) change -> {
            while (change.next()) {
                for (Node node : change.getAddedSubList()) {
                    if (node instanceof TextField || node instanceof ComboBox) {
                        ((javafx.scene.control.Control) node).setPrefWidth(210);
                    }
                }
            }
        });
        return grid;
    }

    /** Mark a control as missing or wrong, or remove the mark. */
    public static boolean mark(Node control, boolean valid) {
        control.getStyleClass().remove("invalid");
        if (!valid) {
            control.getStyleClass().add("invalid");
        }
        return valid;
    }
}

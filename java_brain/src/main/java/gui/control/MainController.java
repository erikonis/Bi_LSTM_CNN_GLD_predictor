package gui.control;

import java.util.List;
import java.util.Optional;
import java.util.concurrent.Callable;
import java.util.function.Consumer;
import java.util.prefs.Preferences;
import java.util.stream.Collectors;

import control.PythonComms;
import gui.data.Models;
import gui.live.LiveController;
import gui.live.Market;
import gui.styles.Theme;
import gui.view.MainView;
import javafx.animation.Animation;
import javafx.animation.KeyFrame;
import javafx.animation.Timeline;
import javafx.application.HostServices;
import javafx.application.Platform;
import javafx.scene.control.Alert;
import javafx.scene.control.ButtonType;
import javafx.scene.control.Label;
import javafx.util.Duration;

/** Connects the controls of the window with the Python engine. */
public class MainController {
    private final MainView view;
    private final PythonComms python;
    private final Preferences stored = Preferences.userNodeForPackage(MainController.class);
    private Theme theme = Theme.valueOf(stored.get("theme", Theme.LIGHT.name()));

    public MainController(MainView view, PythonComms python, HostServices browser) {
        this.view = view;
        this.python = python;
        new LiveController(view.live, view.marketList, python, browser);
        InferenceControl.initDynamicSelectors(view);
        ManagementControl.initSelectors(view);
        TrainController.init(view);

        view.setTheme(theme);
        view.btnTheme.setOnAction(e -> {
            theme = theme == Theme.LIGHT ? Theme.DARK : Theme.LIGHT;
            stored.put("theme", theme.name());
            view.setTheme(theme);
        });
        view.btnPredict.setOnAction(e -> predict());
        view.btnFill.setOnAction(e -> fill());
        view.btnModelDel.setOnAction(e -> delete());
        view.btnTickerUpdate.setOnAction(e -> update());
        view.btnStartTrain.setOnAction(e -> train());
        fill();

        Timeline state = new Timeline(new KeyFrame(Duration.seconds(1), e -> view.engineState.setText(
                python.isStopped() ? "The engine has stopped. The reason is in the folder logs."
                        : python.isReady() ? "" : "Starting the engine...")));
        state.setCycleCount(Animation.INDEFINITE);
        state.play();
    }

    /** Run a task beside the window. Its result or the reason of its failure is shown in the window. */
    private static <T> void run(Callable<T> task, Consumer<T> done, Consumer<String> failed) {
        Thread thread = new Thread(() -> {
            try {
                T result = task.call();
                Platform.runLater(() -> done.accept(result));
            } catch (Exception e) {
                Platform.runLater(() -> failed.accept(e.getMessage()));
            }
        }, "task");
        thread.setDaemon(true);
        thread.start();
    }

    private static void show(Label label, String text, boolean failure) {
        label.setText(text);
        label.getStyleClass().remove("failure");
        if (failure) {
            label.getStyleClass().add("failure");
        }
    }

    /** Enter the prices of the last day of the selected market. */
    private void fill() {
        String ticker = view.tickerSelector.getValue();
        if (!MainView.mark(view.tickerSelector, ticker != null && !ticker.isEmpty())) {
            return;
        }
        view.btnFill.setDisable(true);
        show(view.dayInfo, "Loading...", false);
        run(() -> {
            var response = python.ask("live", java.util.Map.of("symbol", ticker));
            if (!response.path("status").asText().equals("success")) {
                throw new IllegalStateException(response.path("message").asText());
            }
            return Market.read(response);
        }, market -> {
            view.btnFill.setDisable(false);
            Market.Candle day = market.daily().get(market.daily().size() - 1);
            InferenceControl.enter(view, day);
            show(view.dayInfo, "Prices of " + day.time() + (market.running() ? ", still trading. The close is the current price."
                    : "."), false);
        }, reason -> {
            view.btnFill.setDisable(false);
            show(view.dayInfo, reason, true);
        });
    }

    private void predict() {
        show(view.output, "", false);
        if (!InferenceControl.validateInputs(view)) {
            return;
        }
        String ticker = view.tickerSelector.getValue(), model = view.modelSelector.getValue();
        double open = InferenceControl.number(view.fieldOpen), high = InferenceControl.number(view.fieldHigh);
        double low = InferenceControl.number(view.fieldLow), close = InferenceControl.number(view.fieldClose);
        long volume = (long) InferenceControl.number(view.fieldVolume);
        view.btnPredict.setDisable(true);
        view.btnPredict.setText("Reading the news and calculating...");
        Runnable end = () -> {
            view.btnPredict.setDisable(false);
            view.btnPredict.setText("Forecast");
        };
        run(() -> python.getPrediction(ticker, model, open, high, low, close, volume), prices -> {
            end.run();
            String expected = prices.stream().map(Market::format).collect(Collectors.joining(", "));
            show(view.output, prices.size() == 1 ? String.format("Next close %s  (%+.2f%%)", expected,
                    (prices.get(0) / close - 1) * 100) : expected, false);
        }, reason -> {
            end.run();
            show(view.dayInfo, reason, true);
        });
    }

    private void delete() {
        String model = view.managementModelSelector.getValue();
        if (!MainView.mark(view.managementModelSelector, model != null)
                || !confirmed("Delete the network " + model + "?")) {
            return;
        }
        run(() -> Optional.ofNullable(python.deleteModel(model)), failure -> {
            if (failure.isEmpty()) {
                Models.deleteModel(model);
                refreshModels();
            }
            show(view.managementState, failure.orElse("Deleted " + model + "."), failure.isPresent());
        }, reason -> show(view.managementState, reason, true));
    }

    private void update() {
        String ticker = view.managementTickerSelector.getValue();
        if (!MainView.mark(view.managementTickerSelector, ticker != null)) {
            return;
        }
        view.btnTickerUpdate.setDisable(true);
        show(view.managementState, "Loading the prices and reading the news...", false);
        run(() -> Optional.ofNullable(python.update(ticker)), failure -> {
            view.btnTickerUpdate.setDisable(false);
            show(view.managementState, failure.orElse("The dataset of " + ticker + " is up to date."),
                    failure.isPresent());
        }, reason -> {
            view.btnTickerUpdate.setDisable(false);
            show(view.managementState, reason, true);
        });
    }

    private void train() {
        if (!TrainController.validate(view)) {
            return;
        }
        var settings = TrainController.collectTrainingParams(view);
        view.btnStartTrain.setDisable(true);
        String running = "The training runs. The other pages stay usable.";
        show(view.trainState, running, false);
        Timeline progress = new Timeline(new KeyFrame(Duration.seconds(3), e -> run(
                () -> python.ask("progress", settings).path("progress").asText(), text -> {
                    if (view.btnStartTrain.isDisabled() && !text.isEmpty()) {
                        show(view.trainState, running + "\n" + text, false);
                    }
                }, reason -> { })));
        progress.setCycleCount(Animation.INDEFINITE);
        progress.play();
        run(() -> Optional.ofNullable(python.train(settings)), failure -> {
            progress.stop();
            view.btnStartTrain.setDisable(false);
            if (failure.isEmpty()) {
                Models.initialize();
                refreshModels();
            }
            show(view.trainState, failure.orElse("Trained " + settings.get("name")
                    + ". It is available on the page Stored networks, and its evaluation in data/models."),
                    failure.isPresent());
        }, reason -> {
            progress.stop();
            view.btnStartTrain.setDisable(false);
            show(view.trainState, reason, true);
        });
    }

    /** Ask before a training or an update is interrupted. */
    public boolean mayClose() {
        return !view.btnStartTrain.isDisabled() && !view.btnTickerUpdate.isDisabled()
                || confirmed("A training or an update is still running. Close anyway and lose it?");
    }

    private void refreshModels() {
        InferenceControl.refreshSelectors(view);
        ManagementControl.initSelectors(view);
    }

    private static boolean confirmed(String question) {
        Alert alert = new Alert(Alert.AlertType.CONFIRMATION, question);
        alert.setHeaderText(null);
        return alert.showAndWait().filter(button -> button == ButtonType.OK).isPresent();
    }
}

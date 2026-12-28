package gui.control;

import java.util.List;
import java.util.Locale;

import gui.data.Models;
import gui.live.Market;
import gui.view.MainView;
import javafx.scene.control.TextField;

/**
 * InferenceControl manages the selectors and input validation for the
 * inference pane. It keeps the model and ticker lists synchronized and
 * validates numeric input fields.
 */
public class InferenceControl {
    private static final String NEUTRAL = "";
    private static boolean isUpdating = false;

    /**
     * Mark the selectors and fields that are empty or not a positive number.
     *
     * @return true if all inputs are valid
     */
    public static boolean validateInputs(MainView view) {
        boolean valid = MainView.mark(view.tickerSelector, selected(view.tickerSelector.getValue()));
        valid &= MainView.mark(view.modelSelector, selected(view.modelSelector.getValue()));
        for (TextField field : new TextField[] {view.fieldOpen, view.fieldHigh, view.fieldLow, view.fieldClose,
                view.fieldVolume}) {
            valid &= MainView.mark(field, number(field) > 0);
        }
        return valid;
    }

    private static boolean selected(String value) {
        return value != null && !value.equals(NEUTRAL);
    }

    /** The number in a field with a decimal point or comma, or NaN. */
    public static double number(TextField field) {
        try {
            return Double.parseDouble(field.getText().strip().replace(',', '.'));
        } catch (NumberFormatException e) {
            return Double.NaN;
        }
    }

    /** Write the prices of a day into the fields. */
    public static void enter(MainView view, Market.Candle day) {
        view.fieldOpen.setText(text(day.open()));
        view.fieldHigh.setText(text(day.high()));
        view.fieldLow.setText(text(day.low()));
        view.fieldClose.setText(text(day.close()));
        view.fieldVolume.setText(String.valueOf((long) day.volume()));
    }

    private static String text(double price) {
        return String.format(Locale.ROOT, "%.4f", price);
    }

    /**
     * Initialize dynamic behavior for model/ticker selectors so that
     * selecting one filters the other and keeps a neutral option.
     *
     * @param view main view containing selectors
     */
    public static void initDynamicSelectors(MainView view) {
        // Initial population
        resetModelList(view);
        resetTickerList(view);

        // The first network is selected at the start
        List<String> tickers = view.tickerSelector.getItems();
        if (tickers.size() > 1) {
            view.tickerSelector.getSelectionModel().select(1);
            view.modelSelector.getItems().setAll(Models.tickerToModels.get(tickers.get(1)));
            view.modelSelector.getSelectionModel().selectFirst();
        }

        // 1. Model Selection Listener
        view.modelSelector.setOnAction(e -> {
            if (isUpdating) return;
            String selectedModel = view.modelSelector.getValue();

            isUpdating = true;
            if (selectedModel == null || selectedModel.equals(NEUTRAL)) {
                resetTickerList(view);
            } else {
                List<String> valid = Models.modelToTickers.get(selectedModel);
                
                // Rebuild list with Neutral always at the top
                view.tickerSelector.getItems().setAll(NEUTRAL);
                view.tickerSelector.getItems().addAll(valid);

                // Auto-select the first valid ticker
                if (!valid.isEmpty()) {
                    view.tickerSelector.getSelectionModel().select(valid.get(0));
                }
            }
            isUpdating = false;
        });

        // 2. Ticker Selection Listener
        view.tickerSelector.setOnAction(e -> {
            if (isUpdating) return;
            String selectedTicker = view.tickerSelector.getValue();

            isUpdating = true;
            if (selectedTicker == null || selectedTicker.equals(NEUTRAL)) {
                resetModelList(view);
            } else {
                List<String> valid = Models.tickerToModels.get(selectedTicker);
                
                // Rebuild list with Neutral always at the top
                view.modelSelector.getItems().setAll(NEUTRAL);
                view.modelSelector.getItems().addAll(valid);

                // Auto-select the first valid model
                if (!valid.isEmpty()) {
                    view.modelSelector.getSelectionModel().select(valid.get(0));
                }
            }
            isUpdating = false;
        });
    }

    // Helper methods to ensure the Neutral option is always there
    private static void resetModelList(MainView view) {
        view.modelSelector.getItems().setAll(NEUTRAL);
        view.modelSelector.getItems().addAll(Models.modelToTickers.keySet());
    }

    private static void resetTickerList(MainView view) {
        view.tickerSelector.getItems().setAll(NEUTRAL);
        view.tickerSelector.getItems().addAll(Models.tickerToModels.keySet());
    }

    /**
     * Reset and refresh both model and ticker selectors (used after model updates).
     *
     * @param view main view
     */
    public static void refreshSelectors(MainView view) {
        resetModelList(view);
        resetTickerList(view);
    }
}

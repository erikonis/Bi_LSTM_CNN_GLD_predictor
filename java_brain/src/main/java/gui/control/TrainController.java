package gui.control;

import java.util.HashMap;
import java.util.Map;

import gui.view.MainView;
import javafx.scene.control.TextField;

/** Reads and checks the settings of a training. */
public class TrainController {

    /** Fill the selectors with the supported values. The first one is selected. */
    public static void init(MainView view) {
        view.trainDataSplitSelector.getItems().setAll("expand", "slide");
        view.trainModelSelector.getItems().setAll("PredictorBiLSTMcnn", "PredictorBiLSTMcnnA");
        view.trainTickerSelector.getItems().setAll("GLD");
        view.trainDataSplitSelector.getSelectionModel().selectFirst();
        view.trainModelSelector.getSelectionModel().selectFirst();
        view.trainTickerSelector.getSelectionModel().selectFirst();
    }

    /**
     * Mark the fields that are empty or outside of the possible values.
     *
     * @return true if all settings are valid
     */
    public static boolean validate(MainView view) {
        boolean valid = MainView.mark(view.fieldModelName, view.fieldModelName.getText().matches("[\\w-]+"));
        for (TextField field : new TextField[] {view.fieldEpochs, view.fieldBatch, view.fieldHidden}) {
            valid &= MainView.mark(field, field.getText().matches("[1-9]\\d{0,5}"));
        }
        double dropout = InferenceControl.number(view.fieldDropout);
        valid &= MainView.mark(view.fieldDropout, dropout >= 0 && dropout < 1);
        return valid & MainView.mark(view.fieldLR, InferenceControl.number(view.fieldLR) > 0);
    }

    /**
     * Collect and return a map of training parameters from the UI. The
     * returned map is ready for JSON serialization and forwarding to
     * the Python training endpoint.
     *
     * @param view main view
     * @return map of parameter name -> value
     */
    public static Map<String, Object> collectTrainingParams(MainView view) {
        Map<String, Object> params = new HashMap<>();

        // Required String/Choice arguments
        params.put("model", view.trainModelSelector.getValue());
        params.put("name", view.fieldModelName.getText());
        params.put("ticker", view.trainTickerSelector.getValue());
        params.put("data_split", view.trainDataSplitSelector.getValue());

        // Numeric arguments (Parsing confirmed by validate())
        params.put("epochs", Integer.parseInt(view.fieldEpochs.getText()));
        params.put("batch", Integer.parseInt(view.fieldBatch.getText()));
        params.put("hidden", Integer.parseInt(view.fieldHidden.getText()));
        params.put("lr", InferenceControl.number(view.fieldLR));
        params.put("dropout", InferenceControl.number(view.fieldDropout));

        // Boolean Flags
        params.put("auto_feat", view.cbAutoFeat.isSelected());
        params.put("early_stop", view.cbEarlyStop.isSelected());

        // Metadata
        params.put("info", view.fieldInfo.getText());

        return params;
    }
}

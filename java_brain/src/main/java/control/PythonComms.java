package control;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Map;
import java.util.logging.Logger;

import com.fasterxml.jackson.databind.JsonNode;

import utils.Constants;
import utils.ProjectPaths;

/**
 * PythonComms is a high-level client wrapper that exposes blocking,
 * Java-friendly methods to interact with the Python engine via
 * `PythonService`. It translates method arguments into JSON payloads
 * and parses JSON responses into Java structures.
 */
public class PythonComms {
    private static final Logger logger = Logger.getLogger(Constants.LOG_COMMS_NAME.getValue());

    private final PythonService service;

    /**
     * Initialize the comms wrapper and start the underlying Python service.
     */
    public PythonComms() {
        this.service = new PythonService(ProjectPaths.BRIDGE.getPath().toString());
        try {
            this.service.start();
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    /** @return true as soon as Python accepts commands */
    public boolean isReady() {
        return service.isReady();
    }

    /** @return true if Python has ended or could not be started */
    public boolean isStopped() {
        return service.isStopped();
    }

    /**
     * Send one of the short commands of the live page: live, quotes, search or headlines.
     *
     * @return the response, with the status "success" or "error"
     */
    public JsonNode ask(String action, Object data) {
        return service.sendCommand(action, data, 60);
    }

    /**
     * Request a basic health/test response from Python.
     *
     * @return JsonNode payload returned by the Python test endpoint
     */
    public JsonNode test() {
        return service.sendCommand("test", Map.of(), 5);
    }

    /**
     * Request a prediction from the Python model for a single OHLCV sample.
     *
     * @param ticker ticker symbol
     * @param model model identifier (metadata folder name)
     * @param o open price
     * @param h high price
     * @param l low price
     * @param c close price
     * @param v volume
     * @return list of float predictions
     * @throws IllegalStateException with the reason if there is no prediction
     */
    public ArrayList<Float> getPrediction(String ticker, String model, double o, double h, double l, double c, long v) {
        JsonNode response = service.sendCommand("infer", Map.of("ticker", ticker, "model", model, "open", o, "high", h,
                "low", l, "close", c, "volume", v), 600);
        if (response.get("status").asText().equals("success")) {
            JsonNode predictions = response.get("predictions");

            if (predictions != null && predictions.isArray()) {
                ArrayList<Float> result = new ArrayList<>();
                for (JsonNode prediction : predictions) {
                    result.add(prediction.floatValue());
                }
                return result;
            }
        }
        throw new IllegalStateException(reason(response));
    }

    /**
     * Query the Python engine for the required market and sentiment input
     * column names for a given ticker and model.
     *
     * @param ticker ticker symbol
     * @param model model identifier
     * @return nested list where index 0 is market columns and index 1 is sentiment columns
     */
    public ArrayList<ArrayList<String>> getRequiredInputs(String ticker, String model) {
        JsonNode response = service.sendCommand("get_inputs", Map.of("ticker", ticker, "model", model), 30);
        if (response.get("status").asText().equals("success")) {
            JsonNode marketCols = response.get("market_cols");
            JsonNode sentimentCols = response.get("sentiment_cols");

            if (marketCols != null && marketCols.isArray()) {
                ArrayList<ArrayList<String>> result = new ArrayList<>();
                ArrayList<String> marketList = new ArrayList<>();
                for (JsonNode col : marketCols) {
                    marketList.add(col.asText());
                }
                result.add(marketList);
                ArrayList<String> sentimentList = new ArrayList<>();
                for (JsonNode col : sentimentCols) {
                    sentimentList.add(col.asText());
                }
                result.add(sentimentList);
                return result;
            }
        }
        return null;
    }

    /**
     * Trigger a training run in the Python engine. The provided map is
     * serialized into a flat JSON object and passed to the Python trainer.
     *
     * @param trainingData training configuration and metadata
     * @return null after success, otherwise the reason of the failure
     */
    public String train(Map<String, Object> trainingData) {
        // Without a limit, because a training can take hours. The connection ends with the Python process.
        JsonNode response = service.sendCommand("train", trainingData, 0);
        return reason(response);
    }

    /**
     * Request deletion of a model from the Python-side model registry.
     *
     * @param modelName name of the model metadata folder to delete
     * @return null after success, otherwise the reason of the failure
     */
    public String deleteModel(String modelName){
        JsonNode response = service.sendCommand("delete_model", Map.of("model_name", modelName), 30);
        return reason(response);
    }

    /**
     * Gracefully stop the underlying Python service.
     */
    public void shutdown() {
        service.stop();
    }
    
    /**
     * Forcefully terminate the underlying Python process.
     */
    public void shutdownForcefully() {
        service.forcekill();
    }

    /**
     * Request the Python engine to update dataset(s) for a given ticker.
     *
     * @param ticker ticker symbol to update
     * @return null after success, otherwise the reason of the failure
     */
    public String update(String ticker){
        JsonNode response = service.sendCommand("update_ticker", Map.of("ticker", ticker), 600);
        return reason(response);
    }

    private static String reason(JsonNode response) {
        return response.path("status").asText().equals("success") ? null : response.path("message").asText("Unknown error");
    }
}

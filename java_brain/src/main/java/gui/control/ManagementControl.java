package gui.control;

import gui.data.Models;
import gui.view.MainView;

/** Fills the selectors of the page for networks and data. */
public class ManagementControl {
    public static void initSelectors(MainView view) {
        view.managementModelSelector.getItems().setAll(Models.modelToTickers.keySet());
        view.managementTickerSelector.getItems().setAll(Models.tickerToModels.keySet());
        view.managementTickerSelector.getSelectionModel().selectFirst();
    }
}

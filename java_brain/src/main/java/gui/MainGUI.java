package gui;

import control.PythonComms;
import gui.control.MainController;
import gui.view.MainView;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.scene.Scene;
import javafx.stage.Stage;

/**
 * MainGUI is the JavaFX application entry point. It initializes the
 * `PythonComms` bridge, constructs the main view and controller, and
 * manages clean shutdown behavior.
 */
public class MainGUI extends Application {
    private PythonComms pythonComms;

    @Override
    /**
     * Initialize and display the JavaFX primary stage with the main view.
     *
     * @param primaryStage primary JavaFX stage provided by the runtime
     */
    public void start(Stage primaryStage) {
        // Assume path is provided or handled via Main.java
        pythonComms = new PythonComms();

        MainView view = new MainView();
        MainController controller = new MainController(view, pythonComms, getHostServices());
        Scene scene = new Scene(view, 1240, 780);
        primaryStage.setTitle("Financial Predictor");
        primaryStage.setScene(scene);
        primaryStage.setMinWidth(1130);
        primaryStage.setMinHeight(620);

        primaryStage.setOnCloseRequest(event -> {
            if (!controller.mayClose()) {
                event.consume();
                return;
            }
            pythonComms.shutdownForcefully();
            Platform.exit();
            System.exit(0);
        });
        primaryStage.show();
    }
}

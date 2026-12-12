package neuralforge.gui;

import neuralforge.training.HistoryReader;
import neuralforge.training.TrainingHistory;
import javax.swing.BorderFactory;
import javax.swing.ButtonGroup;
import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JToggleButton;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.FlowLayout;
import java.awt.GridLayout;
import java.io.File;
import java.util.Locale;

public class CurveView extends JPanel{

    private static final long serialVersionUID = 1L;

    private final TrainingCurvePanel chart = new TrainingCurvePanel();
    private final JToggleButton[] metricButtons = new JToggleButton[TrainingCurvePanel.Metric.values().length];
    private final JLabel fileLabel = new JLabel("no history loaded");
    private final JLabel summaryLabel = new JLabel(" ");

    private File lastFolder = new File("results");

    public CurveView(){
        setLayout(new BorderLayout(8, 8));
        setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));

        add(buildToolbar(), BorderLayout.NORTH);
        add(chart, BorderLayout.CENTER);
        add(buildInfoPanel(), BorderLayout.SOUTH);

        showNothing("No training history loaded. Press \"Open history...\" or train a model with: run mnist-tuned");
    }

    private JPanel buildToolbar(){
        JPanel toolbar = new JPanel(new BorderLayout(8, 0));

        JPanel choices = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 0));
        ButtonGroup group = new ButtonGroup();
        for(TrainingCurvePanel.Metric metric : TrainingCurvePanel.Metric.values()){
            JToggleButton button = new JToggleButton(metric.title());
            button.addActionListener(e -> chart.setMetric(metric));
            group.add(button);
            choices.add(button);
            metricButtons[metric.ordinal()] = button;
        }
        metricButtons[chart.getMetric().ordinal()].setSelected(true);
        toolbar.add(choices, BorderLayout.WEST);

        JButton open = new JButton("Open history...");
        open.addActionListener(e -> chooseFile());
        toolbar.add(open, BorderLayout.EAST);
        return toolbar;
    }

    private JPanel buildInfoPanel(){
        JPanel info = new JPanel(new GridLayout(2, 1, 0, 4));
        fileLabel.setForeground(Color.GRAY);
        info.add(fileLabel);
        info.add(summaryLabel);
        return info;
    }

    public TrainingCurvePanel getChart(){
        return chart;
    }

    public JToggleButton getMetricButton(TrainingCurvePanel.Metric metric){
        return metricButtons[metric.ordinal()];
    }

    public String getFileText(){
        return fileLabel.getText();
    }

    public String getSummaryText(){
        return summaryLabel.getText();
    }

    public void showHistory(TrainingHistory history, String name){
        chart.setHistory(history);
        fileLabel.setText("file: " + name);

        StringBuilder html = new StringBuilder("<html>");
        String[] lines = summarize(history);
        for(int i = 0; i < lines.length; i++){
            if(i > 0){
                html.append("<br>");
            }
            html.append(lines[i]);
        }
        html.append("</html>");
        summaryLabel.setText(html.toString());
    }

    public void loadFile(String path){
        TrainingHistory history = HistoryReader.read(path);
        showHistory(history, new File(path).getName());

        File folder = new File(path).getAbsoluteFile().getParentFile();
        if(folder != null){
            lastFolder = folder;
        }
    }

    public void showNothing(String message){
        chart.setHistory(null);
        chart.setMessage(message);
        fileLabel.setText("no history loaded");
        summaryLabel.setText(" ");
    }

    private void chooseFile(){
        JFileChooser chooser = new JFileChooser(lastFolder);
        chooser.setDialogTitle("Open a training history");
        chooser.setFileFilter(new FileNameExtensionFilter("Training history (*.csv)", "csv"));

        if(chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION){
            return;
        }
        try{
            loadFile(chooser.getSelectedFile().getPath());
        }catch(RuntimeException e){
            JOptionPane.showMessageDialog(this, e.getMessage(), "Could not open the history", JOptionPane.ERROR_MESSAGE);
        }
    }

    public static String[] summarize(TrainingHistory history){
        int n = history.epochCount();

        double seconds = 0.0;
        for(int i = 0; i < n; i++){
            if(!Double.isNaN(history.getSeconds(i))){
                seconds += history.getSeconds(i);
            }
        }
        String first = n + (n == 1 ? " epoch" : " epochs");
        if(seconds > 0.0){
            first += ", trained for " + duration(seconds);
        }

        String second;
        int best = history.bestValidationEpoch();
        if(best < 0){
            second = "no validation data in this history";
        }else{
            int last = n - 1;
            while(Double.isNaN(history.getValidationAccuracy(last))){
                last--;
            }
            second = String.format(Locale.US, "validation accuracy: last %.2f%%, best %.2f%% at epoch %d",
                100 * history.getValidationAccuracy(last), 100 * history.getValidationAccuracy(best), best + 1);
        }

        String third = String.format(Locale.US, "loss at the last epoch: training %.4f", history.getTrainLoss(n - 1));
        if(!Double.isNaN(history.getValidationLoss(n - 1))){
            third += String.format(Locale.US, ", validation %.4f", history.getValidationLoss(n - 1));
        }

        return new String[]{first, second, third};
    }

    static String duration(double seconds){
        if(seconds < 60.0){
            return String.format(Locale.US, "%.1f s", seconds);
        }
        long total = Math.round(seconds);
        if(total < 3600){
            return String.format(Locale.US, "%d min %02d s", total / 60, total % 60);
        }
        return String.format(Locale.US, "%d h %02d min", total / 3600, (total % 3600) / 60);
    }
}

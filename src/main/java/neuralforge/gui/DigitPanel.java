package neuralforge.gui;

import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.Timer;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridBagLayout;
import java.util.Locale;

public class DigitPanel extends JPanel{

    private static final long serialVersionUID = 1L;

    private static final int CELL_SIZE = 12;

    private static final int PREVIEW_ZOOM = 3;

    private static final int LIVE_DELAY = 60;

    private static final double SURE = 0.6;

    private static final Color SURE_COLOR = new Color(0x1F6FEB);
    private static final Color UNSURE_COLOR = Color.GRAY;

    private final DigitClassifier classifier;
    private final PixelCanvas canvas;
    private final DrawingPanel drawing;
    private final ProbabilityBars bars;
    private final PicturePanel preview;

    private final Timer liveTimer;

    private final JLabel digitLabel = new JLabel("?", JLabel.CENTER);
    private final JLabel detailLabel = new JLabel();
    private final JCheckBox liveBox = new JCheckBox("Live prediction", true);
    private final JCheckBox centerBox = new JCheckBox("Auto-center", true);

    private boolean answered = false;

    public DigitPanel(DigitClassifier classifier, String modelInfo){
        this.classifier = classifier;

        int side = (int) Math.round(Math.sqrt(classifier.inputSize()));
        if(side * side != classifier.inputSize()){
            throw new IllegalArgumentException("the network takes " + classifier.inputSize() + " inputs, that is not a square picture");
        }
        this.canvas = new PixelCanvas(side);
        this.drawing = new DrawingPanel(canvas, CELL_SIZE);
        this.bars = new ProbabilityBars(classifier.classCount());
        this.preview = new PicturePanel(side, PREVIEW_ZOOM);

        this.liveTimer = new Timer(LIVE_DELAY, e -> predict());
        this.liveTimer.setRepeats(false);

        drawing.setStrokeListener(this::strokeChanged);
        drawing.setReleaseListener(this::strokeFinished);

        liveBox.addActionListener(e -> liveChanged());
        centerBox.addActionListener(e -> centerChanged());

        setLayout(new BorderLayout(12, 12));
        setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));

        JLabel title = new JLabel("Draw a digit with the mouse");
        add(title, BorderLayout.NORTH);

        JPanel drawingHolder = new JPanel(new GridBagLayout());
        drawing.setBorder(BorderFactory.createLineBorder(Color.GRAY));
        drawingHolder.add(drawing);
        add(drawingHolder, BorderLayout.CENTER);

        add(buildResultPanel(), BorderLayout.EAST);
        add(buildBottomPanel(modelInfo), BorderLayout.SOUTH);

        resetResult();
    }

    private JPanel buildResultPanel(){
        JPanel panel = new JPanel(new BorderLayout(0, 8));
        panel.setPreferredSize(new Dimension(260, 0));
        panel.setBorder(BorderFactory.createTitledBorder("Prediction"));

        JPanel top = new JPanel(new BorderLayout(8, 0));
        digitLabel.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 72));
        top.add(digitLabel, BorderLayout.CENTER);

        JPanel previewHolder = new JPanel(new BorderLayout(0, 2));
        preview.setBorder(BorderFactory.createLineBorder(Color.GRAY));
        previewHolder.add(preview, BorderLayout.CENTER);
        JLabel caption = new JLabel("network input", JLabel.CENTER);
        caption.setFont(caption.getFont().deriveFont(10f));
        caption.setForeground(Color.GRAY);
        previewHolder.add(caption, BorderLayout.SOUTH);
        top.add(previewHolder, BorderLayout.EAST);
        panel.add(top, BorderLayout.NORTH);

        panel.add(bars, BorderLayout.CENTER);

        detailLabel.setVerticalAlignment(JLabel.TOP);
        detailLabel.setPreferredSize(new Dimension(230, 56));
        panel.add(detailLabel, BorderLayout.SOUTH);
        return panel;
    }

    private JPanel buildBottomPanel(String modelInfo){
        JPanel bottom = new JPanel(new BorderLayout(8, 4));

        JPanel options = new JPanel(new FlowLayout(FlowLayout.LEFT, 12, 0));
        options.add(liveBox);
        options.add(centerBox);
        bottom.add(options, BorderLayout.WEST);

        JButton clearButton = new JButton("Clear");
        clearButton.addActionListener(e -> clear());

        JButton predictButton = new JButton("Predict");
        predictButton.addActionListener(e -> predict());

        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        buttons.add(clearButton);
        buttons.add(predictButton);
        bottom.add(buttons, BorderLayout.EAST);

        JLabel info = new JLabel(modelInfo);
        info.setForeground(Color.GRAY);
        bottom.add(info, BorderLayout.SOUTH);
        return bottom;
    }

    public PixelCanvas getCanvas(){
        return canvas;
    }

    public DrawingPanel getDrawing(){
        return drawing;
    }

    public ProbabilityBars getBars(){
        return bars;
    }

    public PicturePanel getPreview(){
        return preview;
    }

    public boolean isLive(){
        return liveBox.isSelected();
    }

    public void setLive(boolean live){
        liveBox.setSelected(live);
        liveChanged();
    }

    public boolean isAutoCenter(){
        return centerBox.isSelected();
    }

    public void setAutoCenter(boolean center){
        centerBox.setSelected(center);
        centerChanged();
    }

    public boolean isLivePending(){
        return liveTimer.isRunning();
    }

    public String getDigitText(){
        return digitLabel.getText();
    }

    public String getDetailText(){
        return detailLabel.getText();
    }

    private void strokeChanged(){
        if(liveBox.isSelected()){
            liveTimer.restart();
        }
    }

    private void strokeFinished(){
        if(liveBox.isSelected()){
            predict();
        }
    }

    private void liveChanged(){
        if(liveBox.isSelected()){
            if(!canvas.isEmpty()){
                predict();
            }
        }else{
            liveTimer.stop();
        }
        if(!answered){
            resetResult();
        }
    }

    private void centerChanged(){
        if(answered){
            predict();
        }
    }

    public void clear(){
        liveTimer.stop();
        canvas.clear();
        drawing.repaint();
        resetResult();
    }

    public void predict(){
        liveTimer.stop();

        if(canvas.isEmpty()){
            showAnswer("<html>Nothing drawn yet.</html>");
            return;
        }

        double[] pixels = canvas.getPixels();
        if(centerBox.isSelected()){
            pixels = DigitCentering.center(pixels, canvas.size());
        }
        preview.setPixels(pixels);

        Prediction prediction = classifier.predict(pixels);
        digitLabel.setText(String.valueOf(prediction.digit()));
        digitLabel.setForeground(prediction.confidence() >= SURE ? SURE_COLOR : UNSURE_COLOR);
        bars.setProbabilities(prediction.getProbabilities());

        StringBuilder text = new StringBuilder("<html>");
        text.append(String.format(Locale.US, "confidence %.1f%%", 100 * prediction.confidence()));
        if(classifier.classCount() >= 2){
            int runnerUp = prediction.top(2)[1];
            text.append(String.format(Locale.US, "<br>next: digit %d, %.1f%%", runnerUp, 100 * prediction.probability(runnerUp)));
        }
        if(prediction.confidence() < SURE){
            text.append("<br>not sure about this one");
        }
        text.append("</html>");
        detailLabel.setText(text.toString());
        answered = true;
    }

    private void showAnswer(String detail){
        digitLabel.setText("?");
        digitLabel.setForeground(UNSURE_COLOR);
        detailLabel.setText(detail);
        bars.clear();
        preview.clear();
        answered = false;
    }

    private void resetResult(){
        String hint = liveBox.isSelected() ? "<html>The answer appears while you draw.</html>" : "<html>Press Predict after drawing.</html>";
        showAnswer(hint);
    }
}

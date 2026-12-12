package neuralforge.gui;

import neuralforge.training.TrainingHistory;
import javax.swing.JComponent;
import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.Stroke;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.geom.Ellipse2D;
import java.awt.geom.Line2D;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class TrainingCurvePanel extends JComponent{

    private static final long serialVersionUID = 1L;

    public enum Metric{
        LOSS("Loss"),
        ACCURACY("Accuracy (%)"),
        LEARNING_RATE("Learning rate");

        private final String title;

        Metric(String title){
            this.title = title;
        }

        public String title(){
            return title;
        }
    }

    private static final int LEFT = 72;
    private static final int RIGHT = 22;
    private static final int TOP = 46;
    private static final int BOTTOM = 50;

    private static final int SNAP_MARGIN = 12;

    private static final int MAX_MARKERS = 40;

    private static final Color TRAIN = new Color(0x1F6FEB);
    private static final Color VALIDATION = new Color(0xE8590C);
    private static final Color RATE = new Color(0x2E7D32);
    private static final Color GRID = new Color(0xE3E6EA);
    private static final Color AXIS = new Color(0x6B7480);
    private static final Color TEXT = new Color(0x2B2F36);

    private static final Stroke LINE = new BasicStroke(2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND);
    private static final Stroke THIN = new BasicStroke(1f);
    private static final Stroke DASHED = new BasicStroke(1f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_MITER, 10f, new float[]{5f, 4f}, 0f);

    private TrainingHistory history;
    private Metric metric = Metric.LOSS;
    private String message = "No training history loaded.";

    private int hover = -1;

    public TrainingCurvePanel(){
        setPreferredSize(new Dimension(620, 380));

        MouseAdapter mouse = new MouseAdapter(){
            @Override
            public void mouseMoved(MouseEvent e){
                setHoverEpoch(epochAt(e.getX()));
            }

            @Override
            public void mouseExited(MouseEvent e){
                setHoverEpoch(-1);
            }
        };
        addMouseListener(mouse);
        addMouseMotionListener(mouse);
    }

    public void setHistory(TrainingHistory history){
        this.history = history;
        this.hover = -1;
        repaint();
    }

    public TrainingHistory getHistory(){
        return history;
    }

    public void setMessage(String message){
        this.message = message;
        repaint();
    }

    public String getMessage(){
        return message;
    }

    public void setMetric(Metric metric){
        this.metric = metric;
        this.hover = -1;
        repaint();
    }

    public Metric getMetric(){
        return metric;
    }

    public void setHoverEpoch(int index){
        if(index != hover){
            hover = index;
            repaint();
        }
    }

    public int getHoverEpoch(){
        return hover;
    }

    private int plotLeft(){
        return LEFT;
    }

    private int plotRight(){
        return Math.max(LEFT + 50, getWidth() - RIGHT);
    }

    private int plotTop(){
        return TOP;
    }

    private int plotBottom(){
        return Math.max(TOP + 50, getHeight() - BOTTOM);
    }

    public double xOf(int epochIndex){
        int n = history == null ? 0 : history.epochCount();
        if(n <= 1){
            return (plotLeft() + plotRight()) / 2.0;
        }
        return plotLeft() + (double) epochIndex / (n - 1) * (plotRight() - plotLeft());
    }

    private double yOf(double value, NiceScale scale){
        double share = (value - scale.min()) / (scale.max() - scale.min());
        return plotBottom() - share * (plotBottom() - plotTop());
    }

    public double yOf(double value){
        NiceScale scale = buildScale();
        if(scale == null){
            return Double.NaN;
        }
        return yOf(value, scale);
    }

    public int epochAt(int mouseX){
        if(history == null || history.epochCount() == 0){
            return -1;
        }
        if(mouseX < plotLeft() - SNAP_MARGIN || mouseX > plotRight() + SNAP_MARGIN){
            return -1;
        }
        int n = history.epochCount();
        if(n == 1){
            return 0;
        }
        double position = (mouseX - plotLeft()) / (double) (plotRight() - plotLeft()) * (n - 1);
        int index = (int) Math.round(position);
        return Math.max(0, Math.min(n - 1, index));
    }

    private double[] values(int series){
        if(history == null){
            return null;
        }
        if(metric == Metric.LEARNING_RATE && series == 1){
            return null;
        }

        int n = history.epochCount();
        double[] result = new double[n];
        for(int i = 0; i < n; i++){
            if(metric == Metric.LOSS){
                result[i] = series == 0 ? history.getTrainLoss(i) : history.getValidationLoss(i);
            }else if(metric == Metric.ACCURACY){
                result[i] = 100 * (series == 0 ? history.getTrainAccuracy(i) : history.getValidationAccuracy(i));
            }else{
                result[i] = history.getLearningRate(i);
            }
        }
        return result;
    }

    private static boolean hasNumbers(double[] values){
        if(values == null){
            return false;
        }
        for(double value : values){
            if(!Double.isNaN(value)){
                return true;
            }
        }
        return false;
    }

    private NiceScale buildScale(){
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;

        for(int series = 0; series < 2; series++){
            double[] values = values(series);
            if(values == null){
                continue;
            }
            for(double value : values){
                if(!Double.isNaN(value)){
                    min = Math.min(min, value);
                    max = Math.max(max, value);
                }
            }
        }
        if(min > max){
            return null;
        }
        if(metric != Metric.ACCURACY){
            min = Math.min(min, 0.0);
        }
        return new NiceScale(min, max, 6);
    }

    private static int[] epochTicks(int n){
        if(n <= 0){
            return new int[0];
        }
        int step = 1;
        if(n > 1){
            step = Math.max(1, (int) Math.round(new NiceScale(1, n, 10).spacing()));
        }

        List<Integer> ticks = new ArrayList<>();
        ticks.add(1);
        for(int epoch = step; epoch <= n; epoch += step){
            if(epoch != 1){
                ticks.add(epoch);
            }
        }

        int[] result = new int[ticks.size()];
        for(int i = 0; i < result.length; i++){
            result[i] = ticks.get(i);
        }
        return result;
    }

    private String format(double value){
        if(Double.isNaN(value)){
            return "-";
        }
        if(metric == Metric.LOSS){
            return String.format(Locale.US, "%.4f", value);
        }
        if(metric == Metric.ACCURACY){
            return String.format(Locale.US, "%.2f%%", value);
        }
        return String.format(Locale.US, "%.2e", value);
    }

    private String tickText(NiceScale scale, double value){
        if(metric == Metric.LEARNING_RATE){
            if(Math.abs(value) < scale.spacing() * 1e-9){
                return "0";
            }
            return String.format(Locale.US, "%.1e", value);
        }
        return scale.label(value);
    }

    @Override
    protected void paintComponent(Graphics g){
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

        g2.setColor(Color.WHITE);
        g2.fillRect(0, 0, getWidth(), getHeight());

        if(history == null || history.epochCount() == 0){
            drawCentered(g2, message);
            g2.dispose();
            return;
        }

        NiceScale scale = buildScale();
        if(scale == null){
            drawCentered(g2, "This history has no numbers for " + metric.title().toLowerCase(Locale.US) + ".");
            g2.dispose();
            return;
        }

        drawTitle(g2);
        drawGridAndAxes(g2, scale);
        drawBestEpoch(g2);

        double[] train = values(0);
        double[] validation = values(1);
        if(hasNumbers(validation)){
            drawSeries(g2, validation, VALIDATION, scale);
        }
        drawSeries(g2, train, metric == Metric.LEARNING_RATE ? RATE : TRAIN, scale);

        drawLegend(g2, hasNumbers(validation));
        if(hover >= 0 && hover < history.epochCount()){
            drawHover(g2, scale, train, validation);
        }
        g2.dispose();
    }

    private void drawCentered(Graphics2D g2, String text){
        g2.setColor(AXIS);
        FontMetrics metrics = g2.getFontMetrics();
        int maxWidth = Math.max(50, getWidth() - 40);

        List<String> lines = new ArrayList<>();
        StringBuilder line = new StringBuilder();
        for(String word : text.split(" ")){
            if(line.length() > 0 && metrics.stringWidth(line + " " + word) > maxWidth){
                lines.add(line.toString());
                line = new StringBuilder();
            }
            if(line.length() > 0){
                line.append(' ');
            }
            line.append(word);
        }
        lines.add(line.toString());

        int lineHeight = metrics.getHeight();
        int y = (getHeight() - lines.size() * lineHeight) / 2 + metrics.getAscent();
        for(String oneLine : lines){
            int x = (getWidth() - metrics.stringWidth(oneLine)) / 2;
            g2.drawString(oneLine, Math.max(4, x), y);
            y += lineHeight;
        }
    }

    private void drawTitle(Graphics2D g2){
        g2.setFont(g2.getFont().deriveFont(Font.BOLD, 14f));
        g2.setColor(TEXT);
        g2.drawString(metric.title(), plotLeft(), plotTop() - 18);
    }

    private void drawGridAndAxes(Graphics2D g2, NiceScale scale){
        g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 11f));
        FontMetrics metrics = g2.getFontMetrics();
        int left = plotLeft();
        int right = plotRight();
        int top = plotTop();
        int bottom = plotBottom();

        g2.setStroke(THIN);

        for(double tick : scale.ticks()){
            int y = (int) Math.round(yOf(tick, scale));
            g2.setColor(GRID);
            g2.drawLine(left, y, right, y);
            String text = tickText(scale, tick);
            g2.setColor(AXIS);
            g2.drawString(text, left - 8 - metrics.stringWidth(text), y + metrics.getAscent() / 2 - 1);
        }

        int n = history.epochCount();
        for(int epoch : epochTicks(n)){
            int x = (int) Math.round(xOf(epoch - 1));
            g2.setColor(GRID);
            g2.drawLine(x, top, x, bottom);
            String text = String.valueOf(epoch);
            g2.setColor(AXIS);
            g2.drawString(text, x - metrics.stringWidth(text) / 2, bottom + 16);
        }

        g2.setColor(AXIS);
        g2.drawLine(left, bottom, right, bottom);
        g2.drawLine(left, top, left, bottom);

        String title = "epoch";
        g2.drawString(title, (left + right) / 2 - metrics.stringWidth(title) / 2, bottom + 36);
    }

    private void drawBestEpoch(Graphics2D g2){
        if(metric == Metric.LEARNING_RATE){
            return;
        }
        int best = history.bestValidationEpoch();
        if(best < 0){
            return;
        }

        int x = (int) Math.round(xOf(best));
        g2.setStroke(DASHED);
        g2.setColor(AXIS);
        g2.drawLine(x, plotTop(), x, plotBottom());

        g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 11f));
        String text = "best accuracy: epoch " + (best + 1);
        int width = g2.getFontMetrics().stringWidth(text);

        int textX = x + 5;
        if(textX + width > plotRight()){
            textX = x - 5 - width;
        }
        g2.drawString(text, textX, plotTop() + 13);
        g2.setStroke(THIN);
    }

    private void drawSeries(Graphics2D g2, double[] values, Color color, NiceScale scale){
        int n = values.length;
        boolean markers = n <= MAX_MARKERS;

        g2.setColor(color);
        g2.setStroke(LINE);

        for(int i = 0; i < n; i++){
            if(Double.isNaN(values[i])){
                continue;
            }
            double x = xOf(i);
            double y = yOf(values[i], scale);

            boolean previousExists = i > 0 && !Double.isNaN(values[i - 1]);
            boolean nextExists = i < n - 1 && !Double.isNaN(values[i + 1]);

            if(previousExists){
                g2.draw(new Line2D.Double(xOf(i - 1), yOf(values[i - 1], scale), x, y));
            }

            if(markers || (!previousExists && !nextExists)){
                g2.fill(new Ellipse2D.Double(x - 3, y - 3, 6, 6));
            }
        }
        g2.setStroke(THIN);
    }

    private void drawLegend(Graphics2D g2, boolean withValidation){
        g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 12f));
        FontMetrics metrics = g2.getFontMetrics();

        List<String> names = new ArrayList<>();
        List<Color> colors = new ArrayList<>();
        if(metric == Metric.LEARNING_RATE){
            names.add("learning rate");
            colors.add(RATE);
        }else{
            names.add("training");
            colors.add(TRAIN);
            if(withValidation){
                names.add("validation");
                colors.add(VALIDATION);
            }
        }

        int x = plotRight();
        int y = plotTop() - 22;
        for(int i = names.size() - 1; i >= 0; i--){
            int textWidth = metrics.stringWidth(names.get(i));
            x -= textWidth;
            g2.setColor(TEXT);
            g2.drawString(names.get(i), x, y + metrics.getAscent() / 2 + 1);
            x -= 6 + 20;
            g2.setColor(colors.get(i));
            g2.setStroke(LINE);
            g2.drawLine(x, y, x + 20, y);
            x -= 18;
        }
        g2.setStroke(THIN);
    }

    private void drawHover(Graphics2D g2, NiceScale scale, double[] train, double[] validation){
        int x = (int) Math.round(xOf(hover));

        g2.setStroke(THIN);
        g2.setColor(AXIS);
        g2.drawLine(x, plotTop(), x, plotBottom());

        Color trainColor = metric == Metric.LEARNING_RATE ? RATE : TRAIN;
        markPoint(g2, x, train[hover], trainColor, scale);
        if(hasNumbers(validation)){
            markPoint(g2, x, validation[hover], VALIDATION, scale);
        }

        List<String> lines = new ArrayList<>();
        lines.add("epoch " + (hover + 1));
        if(metric == Metric.LEARNING_RATE){
            lines.add("rate  " + format(train[hover]));
        }else{
            lines.add("training  " + format(train[hover]));
            if(hasNumbers(validation)){
                lines.add("validation  " + format(validation[hover]));
            }
        }

        g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 12f));
        FontMetrics metrics = g2.getFontMetrics();
        int lineHeight = metrics.getHeight();
        int width = 0;
        for(String line : lines){
            width = Math.max(width, metrics.stringWidth(line));
        }
        int boxWidth = width + 16;
        int boxHeight = lines.size() * lineHeight + 10;

        int boxX = x + 12;
        if(boxX + boxWidth > getWidth() - 4){
            boxX = x - 12 - boxWidth;
        }
        int boxY = plotTop() + 24;

        g2.setColor(new Color(255, 255, 255, 235));
        g2.fillRoundRect(boxX, boxY, boxWidth, boxHeight, 8, 8);
        g2.setColor(AXIS);
        g2.drawRoundRect(boxX, boxY, boxWidth, boxHeight, 8, 8);

        g2.setColor(TEXT);
        for(int i = 0; i < lines.size(); i++){
            g2.drawString(lines.get(i), boxX + 8, boxY + 5 + metrics.getAscent() + i * lineHeight);
        }
    }

    private void markPoint(Graphics2D g2, int x, double value, Color color, NiceScale scale){
        if(Double.isNaN(value)){
            return;
        }
        double y = yOf(value, scale);
        g2.setColor(Color.WHITE);
        g2.fill(new Ellipse2D.Double(x - 5, y - 5, 10, 10));
        g2.setColor(color);
        g2.fill(new Ellipse2D.Double(x - 4, y - 4, 8, 8));
    }
}

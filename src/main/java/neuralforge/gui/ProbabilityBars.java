package neuralforge.gui;

import javax.swing.JComponent;
import javax.swing.Timer;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.util.Locale;

public class ProbabilityBars extends JComponent{

    private static final long serialVersionUID = 1L;

    private static final int ROW_HEIGHT = 24;
    private static final int LABEL_WIDTH = 22;
    private static final int PERCENT_WIDTH = 58;

    private static final int ANIMATION_DELAY = 15;
    private static final double EASING = 0.3;
    private static final double SETTLED = 0.0005;

    private static final Color TRACK = new Color(0xE6E9EE);
    private static final Color BAR = new Color(0x9AA7B8);
    private static final Color BEST = new Color(0x1F6FEB);

    private final int rows;

    private final double[] target;
    private final double[] shown;

    private final Timer timer;
    private boolean animated = true;

    private boolean hasValues = false;

    public ProbabilityBars(int rows){
        if(rows <= 0){
            throw new IllegalArgumentException("rows must be positive, got " + rows);
        }
        this.rows = rows;
        this.target = new double[rows];
        this.shown = new double[rows];

        this.timer = new Timer(ANIMATION_DELAY, e -> step());
        setPreferredSize(new Dimension(220, rows * ROW_HEIGHT));
        setOpaque(false);
    }

    public int rowCount(){
        return rows;
    }

    public void setProbabilities(double[] probabilities){
        if(probabilities.length != rows){
            throw new IllegalArgumentException("expected " + rows + " probabilities but got " + probabilities.length);
        }
        for(int i = 0; i < rows; i++){
            double p = probabilities[i];
            if(Double.isNaN(p)){
                throw new IllegalArgumentException("probability " + i + " is not a number");
            }

            target[i] = Math.max(0.0, Math.min(1.0, p));
        }
        hasValues = true;
        startMoving();
    }

    public void clear(){
        for(int i = 0; i < rows; i++){
            target[i] = 0.0;
        }
        hasValues = false;
        startMoving();
    }

    public void setAnimated(boolean animated){
        this.animated = animated;
        if(!animated){
            snap();
        }
    }

    public void snap(){
        timer.stop();
        System.arraycopy(target, 0, shown, 0, rows);
        repaint();
    }

    public double[] getTargetValues(){
        return target.clone();
    }

    public double[] getShownValues(){
        return shown.clone();
    }

    public boolean isMoving(){
        return timer.isRunning();
    }

    public int bestRow(){
        if(!hasValues){
            return -1;
        }
        int best = 0;
        for(int i = 1; i < rows; i++){
            if(target[i] > target[best]){
                best = i;
            }
        }
        return best;
    }

    private void startMoving(){
        if(animated){
            timer.start();
        }else{
            snap();
        }
        repaint();
    }

    private void step(){
        boolean moving = false;
        for(int i = 0; i < rows; i++){
            double gap = target[i] - shown[i];
            if(Math.abs(gap) <= SETTLED){
                shown[i] = target[i];
            }else{
                shown[i] += gap * EASING;
                moving = true;
            }
        }
        repaint();
        if(!moving){
            timer.stop();
        }
    }

    @Override
    protected void paintComponent(Graphics g){
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

        int rowHeight = Math.max(1, getHeight() / rows);
        int barLeft = LABEL_WIDTH;
        int barWidth = Math.max(10, getWidth() - LABEL_WIDTH - PERCENT_WIDTH);
        int thickness = Math.max(4, rowHeight * 11 / 20);
        int best = bestRow();

        Font normal = getFont() == null ? g2.getFont() : getFont();
        Font bold = normal.deriveFont(Font.BOLD);
        Color textColor = getForeground() == null ? Color.BLACK : getForeground();

        for(int i = 0; i < rows; i++){
            int top = i * rowHeight;
            int barTop = top + (rowHeight - thickness) / 2;
            boolean isBest = i == best;

            g2.setFont(isBest ? bold : normal);
            g2.setColor(textColor);
            FontMetrics metrics = g2.getFontMetrics();
            int baseline = top + (rowHeight - metrics.getHeight()) / 2 + metrics.getAscent();
            g2.drawString(String.valueOf(i), 4, baseline);

            g2.setColor(TRACK);
            g2.fillRoundRect(barLeft, barTop, barWidth, thickness, thickness, thickness);

            int fill = (int) Math.round(shown[i] * barWidth);
            if(fill >= 2){
                g2.setColor(isBest ? BEST : BAR);
                g2.fillRoundRect(barLeft, barTop, fill, thickness, thickness, thickness);
            }

            if(hasValues){
                String text = String.format(Locale.US, "%.1f%%", 100 * target[i]);
                g2.setColor(textColor);
                int textWidth = metrics.stringWidth(text);
                g2.drawString(text, getWidth() - textWidth - 2, baseline);
            }
        }
        g2.dispose();
    }
}

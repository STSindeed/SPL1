package neuralforge.gui;

import java.util.Locale;

public class NiceScale{

    private final double niceMin;
    private final double niceMax;
    private final double spacing;

    private final int decimals;

    public NiceScale(double min, double max, int maxTicks){
        if(maxTicks < 2){
            throw new IllegalArgumentException("maxTicks must be at least 2, got " + maxTicks);
        }
        if(Double.isNaN(min) || Double.isNaN(max) || Double.isInfinite(min) || Double.isInfinite(max) || min > max){
            throw new IllegalArgumentException("the range must be finite with min <= max, got " + min + " to " + max);
        }

        if(min == max){
            double pad = min == 0.0 ? 1.0 : Math.abs(min) * 0.1;
            min -= pad;
            max += pad;
        }

        double range = niceNumber(max - min, false);
        double step = niceNumber(range / (maxTicks - 1), true);

        double lowest = Math.floor(min / step) * step;
        double highest = Math.ceil(max / step) * step;

        while((int) Math.round((highest - lowest) / step) + 1 > maxTicks){
            step = nextNiceNumber(step);
            lowest = Math.floor(min / step) * step;
            highest = Math.ceil(max / step) * step;
        }

        spacing = step;
        niceMin = lowest;
        niceMax = highest;

        decimals = Math.max(0, (int) -Math.floor(Math.log10(spacing) + 1e-9));
    }

    private static double nextNiceNumber(double x){
        double exponent = Math.floor(Math.log10(x));
        double fraction = x / Math.pow(10, exponent);

        double next;
        if(fraction < 1.5){
            next = 2;
        }else if(fraction < 3.5){
            next = 5;
        }else{
            next = 10;
        }
        return next * Math.pow(10, exponent);
    }

    private static double niceNumber(double x, boolean round){
        double exponent = Math.floor(Math.log10(x));
        double fraction = x / Math.pow(10, exponent);

        double nice;
        if(round){
            if(fraction < 1.5){
                nice = 1;
            }else if(fraction < 3){
                nice = 2;
            }else if(fraction < 7){
                nice = 5;
            }else{
                nice = 10;
            }
        }else{
            if(fraction <= 1){
                nice = 1;
            }else if(fraction <= 2){
                nice = 2;
            }else if(fraction <= 5){
                nice = 5;
            }else{
                nice = 10;
            }
        }
        return nice * Math.pow(10, exponent);
    }

    public double min(){
        return niceMin;
    }

    public double max(){
        return niceMax;
    }

    public double spacing(){
        return spacing;
    }

    public int decimals(){
        return decimals;
    }

    public double[] ticks(){
        int count = (int) Math.round((niceMax - niceMin) / spacing) + 1;
        double[] ticks = new double[count];
        for(int i = 0; i < count; i++){
            ticks[i] = niceMin + i * spacing;
        }
        return ticks;
    }

    public String label(double value){
        if(Math.abs(value) < spacing * 1e-9){
            value = 0.0;
        }
        return String.format(Locale.US, "%." + decimals + "f", value);
    }
}

package neuralforge.math;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public final class Parallel{

    public interface RangeTask{
        void run(int from, int to);
    }

    private static final class Worker extends Thread{

        Worker(Runnable work, String name){
            super(work, name);

            setDaemon(true);
        }
    }

    private static volatile int threads = 1;
    private static ExecutorService pool = null;

    private Parallel(){
    }

    public static synchronized void setThreads(int count){
        if(count < 0 || count > 1024){
            throw new IllegalArgumentException("the number of threads must be between 0 and 1024, got " + count);
        }
        int wanted = count == 0 ? Runtime.getRuntime().availableProcessors() : count;
        if(wanted == threads){
            return;
        }
        if(pool != null){
            pool.shutdown();
            pool = null;
        }
        threads = wanted;
    }

    public static int getThreads(){
        return threads;
    }

    private static synchronized ExecutorService pool(){
        if(pool == null){
            final int[] counter = {0};
            pool = Executors.newFixedThreadPool(Math.max(1, threads - 1), runnable -> new Worker(runnable, "neuralforge-worker-" + (counter[0]++)));
        }
        return pool;
    }

    public static void forRange(int count, int minPerTask, RangeTask task){
        if(count <= 0){
            return;
        }
        int wanted = threads;
        int parts = Math.min(wanted, Math.max(1, count / Math.max(1, minPerTask)));

        if(parts <= 1 || Thread.currentThread() instanceof Worker){
            task.run(0, count);
            return;
        }

        ExecutorService executor = pool();
        int base = count / parts;
        int extra = count % parts;

        List<Future<?>> futures = new ArrayList<>();
        int start = base + (extra > 0 ? 1 : 0);
        int firstEnd = start;
        for(int i = 1; i < parts; i++){
            final int from = start;
            final int to = start + base + (i < extra ? 1 : 0);
            start = to;
            futures.add(executor.submit(() -> task.run(from, to)));
        }

        Throwable failure = null;
        try{
            task.run(0, firstEnd);
        }catch(Throwable e){
            failure = e;
        }
        for(Future<?> future : futures){
            try{
                future.get();
            }catch(ExecutionException e){
                if(failure == null){
                    failure = e.getCause();
                }
            }catch(InterruptedException e){
                Thread.currentThread().interrupt();
                if(failure == null){
                    failure = e;
                }
            }
        }

        if(failure != null){
            if(failure instanceof RuntimeException){
                throw (RuntimeException) failure;
            }
            if(failure instanceof Error){
                throw (Error) failure;
            }
            throw new RuntimeException(failure);
        }
    }
}

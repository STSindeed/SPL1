package neuralforge.math;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import static neuralforge.TestHelper.*;

public class ParallelTest{

    public static void main(String[] args){
        int before = Parallel.getThreads();
        try{
            testThreadCount();
            testEveryRowExactlyOnce();
            testRanges();
            testSmallWorkStaysOnOneThread();
            testOneThreadStaysOnTheCaller();
            testWorkersAreUsed();
            testErrorsArePassedOn();
            testNestedCalls();
            testManyCalls();
            testChangingTheThreadCount();
            testSameResultAsSequential();
        }finally{
            Parallel.setThreads(before);
        }
        finish();
    }

    private static void testThreadCount(){
        Parallel.setThreads(3);
        check("threads are set", Parallel.getThreads() == 3);
        Parallel.setThreads(0);
        check("0 means all processors", Parallel.getThreads() == Runtime.getRuntime().availableProcessors());
        Parallel.setThreads(1);
        check("back to 1", Parallel.getThreads() == 1);
        expectThrows("negative", () -> Parallel.setThreads(-1));
        expectThrows("too many", () -> Parallel.setThreads(1025));
        check("a failed call changes nothing", Parallel.getThreads() == 1);
    }

    private static void testEveryRowExactlyOnce(){
        int[] counts = {1, 2, 3, 7, 10, 100, 1001};
        int[] threads = {1, 2, 3, 4, 8};
        int[] minimums = {1, 2, 5};
        boolean ok = true;
        for(int count : counts){
            for(int t : threads){
                for(int min : minimums){
                    Parallel.setThreads(t);
                    final int[] hits = new int[count];
                    Parallel.forRange(count, min, (from, to) -> {
                        for(int i = from; i < to; i++){
                            hits[i]++;
                        }
                    });
                    for(int h : hits){
                        ok &= h == 1;
                    }
                }
            }
        }
        check("every index is handled exactly once, for every count, thread number and minimum", ok);
        Parallel.setThreads(1);
    }

    private static void testRanges(){
        Parallel.setThreads(4);
        final List<int[]> ranges = Collections.synchronizedList(new ArrayList<int[]>());
        Parallel.forRange(10, 1, (from, to) -> ranges.add(new int[]{from, to}));
        check("4 ranges for 10 rows and 4 threads", ranges.size() == 4);

        List<int[]> sorted = new ArrayList<>(ranges);
        sorted.sort((a, b) -> Integer.compare(a[0], b[0]));
        boolean contiguous = sorted.get(0)[0] == 0 && sorted.get(sorted.size() - 1)[1] == 10;
        int min = Integer.MAX_VALUE;
        int max = 0;
        for(int i = 0; i < sorted.size(); i++){
            if(i > 0){
                contiguous &= sorted.get(i)[0] == sorted.get(i - 1)[1];
            }
            int size = sorted.get(i)[1] - sorted.get(i)[0];
            min = Math.min(min, size);
            max = Math.max(max, size);
        }
        check("the ranges follow each other without gaps", contiguous);
        check("sizes 3, 3, 2, 2", max == 3 && min == 2);

        ranges.clear();
        Parallel.forRange(10, 4, (from, to) -> ranges.add(new int[]{from, to}));
        check("10 rows with at least 4 per range: 2 ranges", ranges.size() == 2);
        ranges.clear();
        Parallel.setThreads(8);
        Parallel.forRange(3, 1, (from, to) -> ranges.add(new int[]{from, to}));
        check("never more ranges than rows", ranges.size() == 3);

        final AtomicInteger calls = new AtomicInteger();
        Parallel.forRange(0, 1, (from, to) -> calls.incrementAndGet());
        Parallel.forRange(-5, 1, (from, to) -> calls.incrementAndGet());
        check("no rows, no calls", calls.get() == 0);
        Parallel.setThreads(1);
    }

    private static void testSmallWorkStaysOnOneThread(){
        Parallel.setThreads(8);
        final Set<String> names = Collections.synchronizedSet(new HashSet<String>());
        final AtomicInteger calls = new AtomicInteger();
        Parallel.forRange(10, 100, (from, to) -> {
            names.add(Thread.currentThread().getName());
            calls.incrementAndGet();
        });
        check("fewer rows than the minimum: one call, on the calling thread", calls.get() == 1 && names.size() == 1 && names.contains(Thread.currentThread().getName()));
        Parallel.setThreads(1);
    }

    private static void testOneThreadStaysOnTheCaller(){
        Parallel.setThreads(1);
        final Set<String> names = Collections.synchronizedSet(new HashSet<String>());
        Parallel.forRange(1000, 1, (from, to) -> names.add(Thread.currentThread().getName()));
        check("with 1 thread everything runs on the caller", names.size() == 1 && names.contains(Thread.currentThread().getName()));
    }

    private static void testWorkersAreUsed(){
        Parallel.setThreads(4);
        final Set<String> names = Collections.synchronizedSet(new HashSet<String>());
        final int[] sink = new int[1];
        Parallel.forRange(400, 1, (from, to) -> {
            names.add(Thread.currentThread().getName());

            long x = 0;
            for(int i = 0; i < 2000000; i++){
                x += i % 7;
            }
            synchronized(sink){
                sink[0] += (int) (x & 1);
            }
        });
        boolean workers = false;
        for(String name : names){
            workers |= name.startsWith("neuralforge-worker-");
        }
        check("more than one thread did the work, got " + names, names.size() >= 2 && workers);
        check("the caller did a part too", names.contains(Thread.currentThread().getName()));
        Parallel.setThreads(1);
    }

    private static void testErrorsArePassedOn(){
        Parallel.setThreads(4);

        final AtomicInteger finished = new AtomicInteger();
        String message = null;
        try{
            Parallel.forRange(100, 1, (from, to) -> {
                if(to == 100){
                    throw new IllegalStateException("worker failed");
                }
                finished.incrementAndGet();
            });
        }catch(IllegalStateException e){
            message = e.getMessage();
        }
        check("an error of a worker arrives at the caller, got " + message, "worker failed".equals(message));
        check("the other parts were finished before the error was thrown", finished.get() == 3);

        String own = null;
        try{
            Parallel.forRange(100, 1, (from, to) -> {
                if(from == 0){
                    throw new IllegalArgumentException("caller failed");
                }
            });
        }catch(IllegalArgumentException e){
            own = e.getMessage();
        }
        check("an error of the caller's own part, got " + own, "caller failed".equals(own));

        boolean error = false;
        try{
            Parallel.forRange(100, 1, (from, to) -> {
                if(to == 100){
                    throw new AssertionError("boom");
                }
            });
        }catch(AssertionError e){
            error = true;
        }
        check("an Error is passed on", error);

        final int[] hits = new int[50];
        Parallel.forRange(50, 1, (from, to) -> {
            for(int i = from; i < to; i++){
                hits[i]++;
            }
        });
        boolean ok = true;
        for(int h : hits){
            ok &= h == 1;
        }
        check("the pool still works after errors", ok);
        Parallel.setThreads(1);
    }

    private static void testNestedCalls(){
        Parallel.setThreads(3);
        final int[] hits = new int[60];
        Thread runner = new Thread(() -> Parallel.forRange(6, 1, (from, to) -> {
            for(int outer = from; outer < to; outer++){
                final int base = outer * 10;
                Parallel.forRange(10, 1, (f, t) -> {
                    for(int i = f; i < t; i++){
                        hits[base + i]++;
                    }
                });
            }
        }));
        runner.setDaemon(true);
        runner.start();
        try{
            runner.join(10000);
        }catch(InterruptedException e){
            Thread.currentThread().interrupt();
        }
        check("the nested call finishes (no deadlock)", !runner.isAlive());
        boolean ok = true;
        for(int h : hits){
            ok &= h == 1;
        }
        check("and covers everything once", ok);
        Parallel.setThreads(1);
    }

    private static void testManyCalls(){
        Parallel.setThreads(4);
        final AtomicInteger total = new AtomicInteger();
        for(int call = 0; call < 2000; call++){
            Parallel.forRange(16, 1, (from, to) -> total.addAndGet(to - from));
        }
        check("2000 calls in a row, every row counted", total.get() == 2000 * 16);
        Parallel.setThreads(1);
    }

    private static void testChangingTheThreadCount(){
        boolean ok = true;
        for(int t : new int[]{2, 5, 1, 3, 8, 2}){
            Parallel.setThreads(t);
            final int[] hits = new int[64];
            Parallel.forRange(64, 1, (from, to) -> {
                for(int i = from; i < to; i++){
                    hits[i]++;
                }
            });
            for(int h : hits){
                ok &= h == 1;
            }
        }
        check("the pool is rebuilt when the number of threads changes", ok);
        Parallel.setThreads(1);
    }

    private static void testSameResultAsSequential(){
        final double[] input = new double[5000];
        for(int i = 0; i < input.length; i++){
            input[i] = Math.sin(i) * 3.7;
        }
        Parallel.setThreads(1);
        final double[] expected = new double[input.length];
        Parallel.forRange(input.length, 1, (from, to) -> {
            for(int i = from; i < to; i++){
                expected[i] = input[i] * input[i] + Math.sqrt(Math.abs(input[i]));
            }
        });
        boolean same = true;
        for(int t : new int[]{2, 3, 7}){
            Parallel.setThreads(t);
            final double[] actual = new double[input.length];
            Parallel.forRange(input.length, 1, (from, to) -> {
                for(int i = from; i < to; i++){
                    actual[i] = input[i] * input[i] + Math.sqrt(Math.abs(input[i]));
                }
            });
            same &= java.util.Arrays.equals(actual, expected);
        }
        check("the same numbers on 1, 2, 3 and 7 threads", same);
        Parallel.setThreads(1);
    }
}

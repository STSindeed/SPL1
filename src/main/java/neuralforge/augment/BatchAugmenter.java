package neuralforge.augment;

import neuralforge.math.Matrix;

public interface BatchAugmenter{

    Matrix augment(Matrix batch);
}

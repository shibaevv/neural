package micrograd;

import java.util.List;

public interface Module {

    /** Returns a list of parameters for this module. */
    List<Value> parameters();

    /** Resets gradients of all parameters to zero. */
    default void zeroGrad() {
        for (Value p : parameters()) {
            p.setGrad(0.0);
        }
    }

}

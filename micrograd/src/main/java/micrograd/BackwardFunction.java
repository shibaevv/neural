package micrograd;

@FunctionalInterface
public interface BackwardFunction {

    void apply();

}

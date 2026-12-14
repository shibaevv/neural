package micrograd;

@FunctionalInterface
interface BackwardFunction {

    void apply();

    static BackwardFunction EMPTY = () -> {};

}

package micrograd;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import lombok.AccessLevel;
import lombok.Builder;
import lombok.Getter;
import lombok.Setter;

/** Stores a single scalar value and its gradient. */
@Getter
@Builder
public class Value {

    private double data;

    @Builder.Default
    private double grad = 0.0;

    /** children */
    private final Set<Value> prev;

    /** the operation that produced this node, for graphviz / debugging / etc */
    private final String op;

    private final String label;

    @Setter(value = AccessLevel.PACKAGE)
    @Builder.Default
    private BackwardFunction backward = BackwardFunction.EMPTY;

    public static Value of(double other) {
        return Value.builder()
                .data(other)
                .build();
    }

    @Override
    public String toString() {
        return "" + this.data;
    }

    public void addData(double value) {
        this.data += value;
    }

    public void zeroGrad() {
        this.grad = 0.0;
    }

    public void addGrad(double value) {
        this.grad += value;
    }

    public Value add(Value other) {
        final var output = Value.builder()
                .data(this.data + other.data)
                .prev(new HashSet<>(Arrays.asList(this, other)))
                .op("+")
                //.label("?")
                .build();
        output.backward = () -> {
            this.addGrad(output.grad);
            other.addGrad(output.grad);
        };
        return output;
    }

    public Value add(double other) {
        return this.add(Value.of(other));
    }

    // Negation
    public Value negate() {
        return this.mul(-1);
    }

    // Subtraction
    public Value sub(Value other) {
        return this.add(other.negate());
    }

    public Value sub(double other) {
        return this.sub(Value.of(other));
    }

    // Multiplication
    public Value mul(Value other) {
        final var output = Value.builder()
                .data(this.data * other.data)
                .prev(new HashSet<>(Arrays.asList(this, other)))
                .op("*")
                //.label("?")
                .build();
        output.backward = () -> {
            this.addGrad(other.data * output.grad);
            other.addGrad(this.data * output.grad);
        };
        return output;
    }

    public Value mul(double other) {
        return this.mul(Value.of(other));
    }

    // Division: defined as multiplication by the reciprocal.
    public Value div(Value other) {
        return this.mul(other.pow(-1));
    }

    public Value div(double other) {
        return this.div(Value.of(other));
    }

    // Exponent
    public Value pow(double exponent) {
        final var output = Value.builder()
                .data(Math.pow(this.data, exponent))
                .prev(new HashSet<>(Arrays.asList(this)))
                .op("**" + exponent)
                //.label("?")
                .build();
        output.backward = () -> this.addGrad(exponent * Math.pow(this.data, exponent - 1) * output.grad);
        return output;
    }

    // tanh activation function
    public Value tanh() {
        final var output = Value.builder()
                .data(Math.tanh(this.data))
                .prev(new HashSet<>(Arrays.asList(this)))
                .op("tanh")
                //.label("?")
                .build();
        output.backward = () -> this.addGrad((1 - output.data * output.data) * output.grad);
        return output;
    }

    // Exponential. e power x 
    public Value exp() {
        final var output = Value.builder()
                .data(Math.exp(this.data))
                .prev(new HashSet<>(Arrays.asList(this)))
                .op("exp")
                //.label("?")
                .build();
        output.backward = () -> this.addGrad(output.data * output.grad);
        return output;
    }

    // Backward pass using topological sort
    public void backward() {
        final List<Value> topo = new ArrayList<>();
        final Set<Value> visited = new HashSet<>();
        buildTopo(this, visited, topo);
        this.grad = 1.0;
        Collections.reverse(topo);
        topo.forEach(node -> node.backward.apply());
    }

    private void buildTopo(Value v, Set<Value> visited, List<Value> topo) {
        if (!visited.contains(v)) {
            visited.add(v);
            Optional.ofNullable(v.prev).ifPresent(children ->
                children.forEach(child -> buildTopo(child, visited, topo)));
            topo.add(v);
        }
    }

}

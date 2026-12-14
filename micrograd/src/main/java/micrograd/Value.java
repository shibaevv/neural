package micrograd;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import lombok.Builder;
import lombok.Getter;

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

    @Builder.Default
    private BackwardFunction backward = () -> {};

    public static Value of(double other) {
        return Value.builder()
                .data(other)
                .build();
    }

    public void addData(double value) {
        this.data += value;
    }

    public void zeroGrad() {
        this.grad = 0.0;
    }

    public Value add(Value other) {
        final var output = Value.builder()
                .data(this.data + other.data)
                .prev(new HashSet<>(Arrays.asList(this, other)))
                .op("+")
                //.label("?")
                .build();
        output.backward = () -> {
            this.grad += output.grad;
            other.grad += output.grad;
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
            this.grad += other.data * output.grad;
            other.grad += this.data * output.grad;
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
        output.backward = () -> this.grad += exponent * Math.pow(this.data, exponent - 1) * output.grad;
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
        output.backward = () -> this.grad += (1 - output.data * output.data) * output.grad;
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
        output.backward = () ->  this.grad += output.data * output.grad;
        return output;
    }

    // ReLU activation function
    public Value relu() {
        final var output = Value.builder()
                .data(this.data < 0 ? 0 : this.data)
                .prev(new HashSet<>(Arrays.asList(this)))
                .op("ReLU")
                //.label("?")
                .build();
        output.backward = () -> this.grad += (this.data > 0 ? 1.0 : 0.0) * output.grad;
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

    @Override
    public String toString() {
        return "" + this.data;
    }

}

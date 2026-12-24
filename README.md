# Neural

## Build commands
<details>
<summary>Click to expand</summary>

    curl -s "https://get.sdkman.io" | bash
    sdk list java
    sdk install java 26.0.2.1+1-tem
    sdk use java 26.0.2.1+1-tem

    ./mvnw -version
    ./mvnw eclipse:clean eclipse:eclipse
    ./mvnw dependency:resolve-sources
    ./mvnw dependency:tree -DoutputFile=dependency.txt
    ./mvnw clean install

    ./mvnw spring-boot:run -pl micrograd

    ps aux | grep java
    kill -9 PID

</details>

#Docker

## Option 1: Using a Multi-Stage Dockerfile
    ./mvnw clean install
    docker build . --file docker/java/Dockerfile -t ${module}
    docker run ${module}

## Option 2: Using Cloud Native Buildpacks (Dockerfile ignored)
    ./mvnw spring-boot:build-image -Dspring-boot.build-image.imageName=${module}-native
    docker run docker.io/library/${module}-native:latest

## Option 3: Using GraalVM Native Image technology
    sdk install java 25-graal
    ./mvnw -Pnative package
    ./target/${module}

## References
* [Native Images with Spring Boot and GraalVM](https://www.baeldung.com/spring-native-intro)
* [Building Native Images with Maven: An End-to-End Guide](https://graalvm.github.io/native-build-tools/latest/end-to-end-maven-guide.html)
* [Spring Framework: Ahead of Time Optimizations](https://docs.spring.io/spring-framework/reference/core/aot.html#aot.hints.register-reflection)
* [Download Oracle GraalVM](https://www.graalvm.org/downloads/)

* [Neural network (machine learning)](https://en.wikipedia.org/wiki/Neural_network_(machine_learning))
* [Backpropagation](https://en.wikipedia.org/wiki/Backpropagation)

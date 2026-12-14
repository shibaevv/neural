package micrograd;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

@Retention(RetentionPolicy.RUNTIME)  // Makes it available at runtime via reflection
@Target(ElementType.METHOD)          // Restricts usage strictly to methods
public @interface CustomName {

    String value();

}

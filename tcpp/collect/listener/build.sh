#!/usr/bin/env bash
# Build the listener jar without sbt, with the Scala 2.12 compiler Spark 3.5 ships for
# spark-shell. Writes the jar where sbt would, which is where prepare_nodes looks.
#   SPARK_HOME=/path/to/spark-3.5.1 [JAVA_HOME=/path/to/jdk] tcpp/collect/listener/build.sh
set -euo pipefail
: "${SPARK_HOME:?set SPARK_HOME to a Spark 3.5 installation}"
here=$(cd "$(dirname "$0")" && pwd)
java=${JAVA_HOME:+$JAVA_HOME/bin/}java
jar=${JAVA_HOME:+$JAVA_HOME/bin/}jar
jars=$SPARK_HOME/jars
compiler=$(ls "$jars"/scala-compiler-2.12.*.jar "$jars"/scala-library-2.12.*.jar \
  "$jars"/scala-reflect-2.12.*.jar | tr '\n' ':')
classpath=$(ls "$jars"/*.jar | grep -v tcpp-listener | tr '\n' ':')
out=$here/target/scala-2.12
classes=$(mktemp -d)
trap 'rm -rf "$classes"' EXIT
"$java" -cp "$compiler" scala.tools.nsc.Main -deprecation -classpath "$classpath" \
  -d "$classes" "$here"/src/main/scala/org/apache/spark/tcpp/*.scala
mkdir -p "$out"
rm -f "$out/tcpp-listener_2.12-0.1.0.jar"
"$jar" cf "$out/tcpp-listener_2.12-0.1.0.jar" -C "$classes" .
echo "$out/tcpp-listener_2.12-0.1.0.jar"

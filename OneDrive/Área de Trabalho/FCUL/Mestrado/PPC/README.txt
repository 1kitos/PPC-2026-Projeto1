& "C:\CAMINHO\JDK21\bin\java.exe" -version

& "C:\Program Files\Eclipse Adoptium\jdk-21.0.13.9-hotspot\bin\java.exe" -jar target/benchmarks.jar -prof gc -rf json -rff results-jdk21.json





& "C:\CAMINHO\JDK25\bin\java.exe" -version

& "C:\Program Files\Eclipse Adoptium\jdk-25.0.5.8-hotspot\bin\java.exe" -jar target/benchmarks.jar -prof gc -rf json -rff results-jdk25.json
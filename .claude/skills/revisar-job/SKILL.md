---
name: revisar-job
description: Revisa un script de Slurm de SWF antes de lanzarlo
argument-hint: "[slurm/archivo.slurm]"
disable-model-invocation: true
---

Revisa $ARGUMENTS sin lanzarlo:

1. Comprueba la sintaxis con `bash -n`.
2. Confirma que tiene `--mem` y `--time`.
3. Lee el script de Python al que llama y comprueba que sus argumentos existen.
4. Di qué archivos escribe y si alguno ya existe. Los productos finales van a /media/disk/databases/SWF_harmonised y las pruebas a /data/users/mvelasco.
5. Si hay una opción de prueba (enero de 2017), propónla primero.
6. Termina con el comando exacto para que lo lance Marc y el comando para ver su log.
import os
os.environ.setdefault('PYSPARK_PYTHON', r'C:\Users\AMU\AppData\Local\Programs\Python\Python312\python.exe')
os.environ.setdefault('PYSPARK_DRIVER_PYTHON', r'C:\Users\AMU\AppData\Local\Programs\Python\Python312\python.exe')
from pyspark.sql import SparkSession
spark = SparkSession.builder.master('local[2]').appName('env_check').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
df = spark.createDataFrame([(1,'a'),(2,'b')], ['id','val'])
df.show()
print('SPARK_OK')
spark.stop()

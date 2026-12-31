from pyspark.sql import SparkSession
spark = SparkSession.builder.master('local[2]').appName('rdd_test').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
sc = spark.sparkContext
r = sc.parallelize([1,2,3,4]).map(lambda x: x*2).collect()
print('RDD RESULT:', r)
spark.stop()

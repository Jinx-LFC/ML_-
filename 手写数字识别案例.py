import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib
from collections import Counter

#忽略警告
import warnings
warnings.filterwarnings('ignore',module='sklearn')

#1.定义函数，接受用户传入的索引，显示该索引对应的图片
def show_digit(idx):
    #1.读取数据集，获取到源数据
    df=pd.read_csv('./data/手写数字识别.csv')
    #print(df)

    #2.判断传入的索引是否越界
    if idx<0 or idx>len(df)-1:
        print('索引越界')
        return

    #3.获取数据
    x=df.iloc[:,1:]  #所有行，和0列之后的列
    y=df.iloc[:,0]   #所有行，第0列

    #4.查看用户传入的索引对应的图片\
    print(f'该图片对应的数字是:{y.iloc[idx]}')

    #5.查看x的形状
    print(x.iloc[idx].shape)#(784,)
    print(x.iloc[idx].values)#具体的784个像素点数据

    #6.把784个像素点数据还原成28*28的图片
    x=x.iloc[idx].values.reshape(28,28)
    #print(x) 28*28了

    #7.具体绘制灰度图
    plt.imshow(x,cmap='gray')   #灰度图
    plt.axis('off')             #不显示坐标轴
    plt.show()

#2.定义函数，训练模型并保存
def train_model():
    #1.加载数据集
    df=pd.read_csv('./data/手写数字识别.csv')
    #2.数据预处理
    #2.1拆分出特征列
    x=df.iloc[:,1:]     #所有行，和0列之后的列,特征列
    #2.2拆分出标签列
    y=df.iloc[:,0]      #所有行，第0列，标签列
    #2.3打印特征和标签的形状
    print(f'x特征形状：{x.shape}')  #(42000, 784)
    print(f'y标签形状：{y.shape}')  #(42000,)
    print(f'查看所有标签的分布情况:{Counter(y)}')
    #2.4对特征列进行归一化
    x=x/255
    #2.5拆分训练集和测试集
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0,stratify=y)#statify=y，保证训练集和测试集的标签分布一致
    #3.模型训练
    #3.1创建模型对象
    estimator=KNeighborsClassifier(n_neighbors=3)
    #3.2模型训练
    estimator.fit(x_train,y_train)
    #4.模型评估
    print(f'准确率:{estimator.score(x_test,y_test)}')
    #5.保存模型
    joblib.dump(estimator,'./my_model/手写数字识别.pkl')
    print('模型保存成功')

#3.定义函数，测试模型
def use_model():
    #1.加载图片
    x=plt.imread('./data/demo.png')  #28*28像素
    #2.绘制图片
    #plt.imshow(x,cmap='gray')
    #plt.axis('off')
    #plt.show()
    #3.加载模型
    estimator=joblib.load('./my_model/手写数字识别.pkl')
    #4.模型预测
    #查看数据集转换
    print(x.reshape(1,-1).shape)
    #具体的转换动作
    x=x.reshape(1,-1)
    #模型预测
    y_predict=estimator.predict(x)
    print(f'预测结果：{y_predict}')

#4.测试
if __name__=='__main__':
     #show_digit(23)
     #train_model()
     use_model()

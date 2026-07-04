# NUMPY

import numpy as np
# s = np.array([
#     [65, 67, 89,90],
#     [45, 57, 79,98],
#     [75, 86, 91,29],
#     [95, 76, 45,60]])
# print(s)
# sum1=np.sum(s,axis=1)
# print(sum1)
# print(s[:,0])
# print(np.linalg.det(s))
# print(np.linalg.inv(s))
# print(np.linalg.eig(s))
# print(np.transpose(s))
# MATPLOTLIB

# x = np.arange(-3.14,3.14)
# x = np.linspace(0, 2*np.pi, 100)
# y=np.sin(x)
# import matplotlib.pyplot as plt
# plt.plot(x,y)
# plt.grid()
# plt.show()


# solving system of linear equation

# 10x+5y-6z=10
# 2x+2y-6z=-5
# 3x-3y+z=-12

# mat1=np.array([
#     [10,5,-6],
#     [2, 2, -6],
#     [3,-3,1]
# ])
# inverse = np.linalg.inv(mat1)
# mat2=np.array([
#     [10],[-5],[-12]
# ])

# # multiply

# solution= np.matmul(inverse,mat2)
# print(solution)

# from matplotlib import pyplot as plt
# x=[5,2,7]
# y=[2,16,4]
# plt.plot(x,y)
# plt.title('info')
# plt.ylabel('Y axis')
# plt.xlabel('X axis')
# plt.show()

# pandas

import pandas as pd
import numpy as np
data= np.array(['a','b','c'])
s=pd.Series(data)
print(s)

# dataframe

import pandas as pd
data = ([[1,2,3,4,5],
         [3,5,6,7,8]])
df = pd.DataFrame(data)
print (df) 

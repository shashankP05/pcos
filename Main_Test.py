import numpy as np
from Performance import plot


def Testing(savefolder1,savefolder2):

    X_test = np.load(f'{savefolder1}/X_test.npy')
    y_test = np.load(f'{savefolder1}/y_test.npy')
    
    
    from CA_CNet_EffNet import Test
    pred = Test(X_test,savefolder1)
    pred =pred.flatten()
    
    
    from Existing import Test1
    pred1 = Test1(X_test,savefolder1)
    pred1 =pred1.flatten()
    
    
    from Existing import Test2
    pred2 = Test2(X_test,savefolder1)
    pred2 =pred2.flatten()
    
    
    from Existing import Test3
    pred3 = Test3(X_test,savefolder1)
    pred3 =pred3.flatten()
    
    
    from Existing import Test4
    pred4 = Test4(X_test,savefolder1)
    pred4 =pred4.flatten()
    
    
    from Existing import Test5
    pred5 = Test5(X_test,savefolder1)
    pred5 =pred5.flatten()
    
    
    plot(y_test,pred,pred1,pred2,pred3,pred4,pred5,savefolder1,savefolder2)


if __name__ == "__main__":
    # Testing('Features1','Result1')
    Testing('Features2','Result2')


















from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, recall_score, precision_score, f1_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import itertools
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.preprocessing import LabelBinarizer
import matplotlib.font_manager as font_manager
import sklearn.metrics as metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error,cohen_kappa_score
import pickle
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from sklearn.metrics import matthews_corrcoef

def plot_confusion_matrix(cm,savefolder2,  normalize=False,
                          title='Confusion matrix',cmap=plt.cm.Greens ):
    

    classes = ['Infected','Not Infected']
    
    cm=cm[:12,:12]
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontweight='bold', y=1.01, fontname="Times New Roman", fontsize=12)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=0, fontname="Times New Roman", fontweight='bold', fontsize=12)
    plt.yticks(tick_marks, classes, fontname="Times New Roman", fontweight='bold', fontsize=12)
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                  horizontalalignment="center",
                  color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(f"{savefolder2}/confusion.png")
    

def plot(y_test,pred,pred1,pred2,pred3,pred4,pred5,savefolder1,savefolder2): 
    # print(savefolder1,savefolder2)
     
    print("\noverAll Performance for Proposed: \n*******************\n")
    propose_predicted=pred
    y1 = y_test.astype(int)
    y_pred1 = propose_predicted.astype(int)
    cnf_matrix = confusion_matrix(y_test,propose_predicted)
    plot_confusion_matrix(cnf_matrix,savefolder2)
    # Metrics for y_pred1
    accuracy1 = accuracy_score(y_test, y_pred1)
    mse1 = mean_squared_error(y_test, y_pred1)
    mae1 = mean_absolute_error(y_test, y_pred1)
    rmse1 = np.sqrt(mse1)
    recall1 = recall_score(y_test, y_pred1, average='macro')
    precision1 = precision_score(y_test, y_pred1, average='macro', zero_division=0)
    f1_score1 = f1_score(y_test, y_pred1, average='macro')
    tn1 = ((y_test == 0) & (y_pred1 == 0)).sum()
    fp1 = ((y_test == 0) & (y_pred1 != 0)).sum()
    specificity1 = tn1 / (tn1 + fp1) if (tn1 + fp1) > 0 else 0
    print("Accuracy : ", accuracy1)
    print("Recall : ", recall1)
    print("Precision : ", precision1)
    print("F Measure : ", f1_score1)
    print("RMSE:", rmse1)
    print("MAE:", mae1)
    print("MSE:", mse1)
    print("Specificity:", specificity1)
    
    print("\n Performance for Dilated_CNN_Attention_BiLSTM: \n*******************\n")
    predicted=pred1
    y_pred2 = predicted.astype(int)
    # Metrics for y_pred2
    accuracy2 = accuracy_score(y_test, y_pred2)
    mse2 = mean_squared_error(y_test, y_pred2)
    mae2 = mean_absolute_error(y_test, y_pred2)
    rmse2 = np.sqrt(mse2)
    recall2 = recall_score(y_test, y_pred2, average='macro')
    precision2 = precision_score(y_test, y_pred2, average='macro', zero_division=0)
    f1_score2 = f1_score(y_test, y_pred2, average='macro')
    tn2 = ((y_test == 0) & (y_pred2 == 0)).sum()
    fp2 = ((y_test == 0) & (y_pred2 != 0)).sum()
    specificity2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0
    print("Accuracy : ", accuracy2)
    print("Recall : ", recall2)
    print("Precision : ", precision2)
    print("F Measure : ", f1_score2)
    print("RMSE:", rmse2)
    print("MAE:", mae2)
    print("MSE:", mse2)
    print("Specificity:", specificity2)
    
    print("\n Performance for Attention_based_BiLSTM: \n*******************\n")
    predicted=pred2
    y_pred3 = predicted.astype(int)
    accuracy3 = accuracy_score(y_test, y_pred3)
    mse3 = mean_squared_error(y_test, y_pred3)
    mae3 = mean_absolute_error(y_test, y_pred3)
    rmse3 = np.sqrt(mse3)
    recall3 = recall_score(y_test, y_pred3, average='macro')
    precision3 = precision_score(y_test, y_pred3, average='macro', zero_division=0)
    f1_score3 = f1_score(y_test, y_pred3, average='macro')
    tn3 = ((y_test == 0) & (y_pred3 == 0)).sum()
    fp3 = ((y_test == 0) & (y_pred3 != 0)).sum()
    specificity3 = tn3 / (tn3 + fp3) if (tn3 + fp3) > 0 else 0
    print("Accuracy : ", accuracy3)
    print("Recall : ", recall3)
    print("Precision : ", precision3)
    print("F Measure : ", f1_score3)
    print("RMSE:", rmse3)
    print("MAE:", mae3)
    print("MSE:", mse3)
    print("Specificity:", specificity3)
    
    print("\n Performance for CNN_BiLSTM: \n*******************\n")
    predicted=pred3
    y_pred4 = predicted.astype(int)
    accuracy4 = accuracy_score(y_test, y_pred4)
    mse4 = mean_squared_error(y_test, y_pred4)
    mae4 = mean_absolute_error(y_test, y_pred4)
    rmse4 = np.sqrt(mse4)
    recall4 = recall_score(y_test, y_pred4, average='macro')
    precision4 = precision_score(y_test, y_pred4, average='macro', zero_division=0)
    f1_score4 = f1_score(y_test, y_pred4, average='macro')
    tn4 = ((y_test == 0) & (y_pred4 == 0)).sum()
    fp4 = ((y_test == 0) & (y_pred4 != 0)).sum()
    specificity4 = tn4 / (tn4 + fp4) if (tn4 + fp4) > 0 else 0
    print("Accuracy : ", accuracy4)
    print("Recall : ", recall4)
    print("Precision : ", precision4)
    print("F Measure : ", f1_score4)
    print("RMSE:", rmse4)
    print("MAE:", mae4)
    print("MSE:", mse4)
    print("Specificity:", specificity4)
    
    print("\n Performance for CNN_AGRU: \n*******************\n")
    predicted=pred4
    y_pred5 = predicted.astype(int)
    accuracy5 = accuracy_score(y_test, y_pred5)
    mse5 = mean_squared_error(y_test, y_pred5)
    mae5 = mean_absolute_error(y_test, y_pred5)
    rmse5 = np.sqrt(mse5)
    recall5 = recall_score(y_test, y_pred5, average='macro')
    precision5 = precision_score(y_test, y_pred5, average='macro', zero_division=0)
    f1_score5 = f1_score(y_test, y_pred5, average='macro')
    tn5 = ((y_test == 0) & (y_pred5 == 0)).sum()
    fp5 = ((y_test == 0) & (y_pred5 != 0)).sum()
    specificity5 = tn5 / (tn5 + fp5) if (tn5 + fp5) > 0 else 0
    print("Accuracy : ", accuracy5)
    print("Recall : ", recall5)
    print("Precision : ", precision5)
    print("F Measure : ", f1_score5)
    print("RMSE:", rmse5)
    print("MAE:", mae5)
    print("MSE:", mse5)
    print("Specificity:", specificity5)
    
    print("\n Performance for TCN: \n*******************\n")
    predicted=pred5
    y_pred6 = predicted.astype(int)
    accuracy6 = accuracy_score(y_test, y_pred6)
    mse6 = mean_squared_error(y_test, y_pred6)
    mae6 = mean_absolute_error(y_test, y_pred6)
    rmse6 = np.sqrt(mse6)
    recall6 = recall_score(y_test, y_pred6, average='macro')
    precision6 = precision_score(y_test, y_pred6, average='macro', zero_division=0)
    f1_score6 = f1_score(y_test, y_pred6, average='macro')
    tn6 = ((y_test == 0) & (y_pred6 == 0)).sum()
    fp6 = ((y_test == 0) & (y_pred6 != 0)).sum()
    specificity6 = tn6 / (tn6 + fp6) if (tn6 + fp6) > 0 else 0
    print("Accuracy : ", accuracy6)
    print("Recall : ", recall6)
    print("Precision : ", precision6)
    print("F Measure : ", f1_score6)
    print("RMSE:", rmse6)
    print("MAE:", mae6)
    print("MSE:", mse6)
    print("Specificity:", specificity6)

    
    
    
    def Radial_bar_chart(names, values, Range, min_value_full_ring, max_value_full_ring, Title_name, Output_path):
        lith_data = [[name, value] for name, value in zip(names, values)]
        # Create DataFrame
        df = pd.DataFrame(lith_data, columns=['LITH', 'PERCENTAGE'])
        ring_colours = [ [1, 0, 0],[0.29,0.58,0.26] ,[0.49,0.18,0.56] ,[0.93,0.69,0.13] ,[0.85,0.33,0.1] ,[0,0.4471,0.7412]]
        data_len = len(df)
        fig = plt.figure(figsize=(6, 7))
        rect = [0.1, 0.1, 0.8, 0.8]
        # Background chart
        ax_cart = fig.add_axes(rect)
        ax_cart.spines[['right', 'top', 'left', 'bottom']].set_visible(False)
        ax_cart.tick_params(axis='both', left=False, bottom=False,
                            labelbottom=False, labelleft=False)
        # Radial backgrounds
        ax_polar_bg = fig.add_axes(rect, polar=True, frameon=False)
        ax_polar_bg.set_theta_zero_location('N')
        ax_polar_bg.set_theta_direction(1)
        # Draw grey background for each section
        for i in range(data_len):
            ax_polar_bg.barh(i, max_value_full_ring * 1.5 * np.pi / max_value_full_ring,
                              color='grey',
                              alpha=0.1)
        ax_polar_bg.axis('off')
        # Main radial chart
        ax_polar = fig.add_axes(rect, polar=True, frameon=False)
        ax_polar.set_theta_zero_location('N')
        ax_polar.set_theta_direction(1)
        # Define radial grid only for specific angles
        ax_polar.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2])  # 0, 90, 180, 270 degrees
        ax_polar.set_xticklabels(Range,
                              fontdict={'fontsize': 14, 'fontweight': 'bold',
                                        'color': 'black', 'family': 'Times New Roman'})
        # Remove radial grid labels
        ax_polar.set_rgrids([min_value_full_ring, max_value_full_ring/4, max_value_full_ring/2,
                              3*max_value_full_ring/4, max_value_full_ring],
                            labels=['', '', '', '', ''],
                            angle=0,
                            fontsize=14, fontweight='bold',
                            color='black', verticalalignment='center')
        # Apply tick parameters
        ax_polar.tick_params(axis='x', colors='black', size=10, width=1, direction='out', pad=2)
        ax_polar.tick_params(axis='y', colors='black', size=10, width=1, direction='out', pad=2)
        # Normalize values and draw the bars
        for i in range(data_len):
            normalized_value = (df['PERCENTAGE'][i] - min_value_full_ring) * 1.5 * np.pi / (max_value_full_ring - min_value_full_ring)
            ax_polar.barh(i, normalized_value, color=ring_colours[i])
            # Dynamically adjust position for smaller offsets
            text_offset = normalized_value + 0.005  # Small offset of the bar length
            ax_polar.text(normalized_value - text_offset, i, f"{df['PERCENTAGE'][i]:.4f}%",
                          color='black', family='Times New Roman', fontsize=14, fontweight='bold',
                          verticalalignment='center')
        # Hide any existing grid lines
        ax_polar.grid(True, color='grey', linestyle='--', linewidth=0.2, alpha=0.3)
        # Create a legend with specified font properties
        handles = [plt.Line2D([0], [0], color=ring_colours[i], lw=4) for i in range(data_len)]
        ax_polar.legend(handles, df['LITH'], loc='upper right', bbox_to_anchor=(1.1, 1),
                        prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 12})
        # Add a title
        plt.title(Title_name, fontsize=20, fontweight='bold', family='Times New Roman', y=1.13)
        plt.savefig(Output_path, dpi=600)
        plt.show()
        
        
    'Accuracy'
    names = ['TCN', 'CNN_AGRU', 'CNN_BiLSTM', 'A_BiLSTM', 'D_CNN_BiLSTM', 'Proposed']
    values1 = [accuracy6*100,accuracy5*100, accuracy4*100, accuracy3*100, accuracy2*100, accuracy1*100]
    Range1 = ['70', '80', '90', '100']
    Output_path1 = f'{savefolder2}/Accuracy.png'
    Radial_bar_chart(names, values1, Range1, min_value_full_ring=70, max_value_full_ring=100, Title_name='Accuracy', Output_path=Output_path1)
    
    'precision'
    names = ['TCN', 'CNN_AGRU', 'CNN_BiLSTM', 'A_BiLSTM', 'D_CNN_BiLSTM', 'Proposed']
    values1 = [precision6*100,precision5*100, precision4*100, precision3*100, precision2*100, precision1*100]
    Range1 = ['70', '80', '90', '100']
    Output_path1 = f'{savefolder2}/precision.png'
    Radial_bar_chart(names, values1, Range1, min_value_full_ring=70, max_value_full_ring=100, Title_name='Precision', Output_path=Output_path1)
    
    'recall'
    names = ['TCN', 'CNN_AGRU', 'CNN_BiLSTM', 'A_BiLSTM', 'D_CNN_BiLSTM', 'Proposed']
    values1 = [recall6*100,recall5*100, recall4*100, recall3*100, recall2*100, recall1*100]
    Range1 = ['70', '80', '90', '100']
    Output_path1 = f'{savefolder2}/recall.png'
    Radial_bar_chart(names, values1, Range1, min_value_full_ring=70, max_value_full_ring=100, Title_name='Recall', Output_path=Output_path1)
    
    'f1_score'
    names = ['TCN', 'CNN_AGRU', 'CNN_BiLSTM', 'A_BiLSTM', 'D_CNN_BiLSTM', 'Proposed']
    values1 = [f1_score6*100,f1_score5*100, f1_score4*100, f1_score3*100, f1_score2*100, f1_score1*100]
    Range1 = ['70', '80', '90', '100']
    Output_path1 = f'{savefolder2}/f1_score.png'
    Radial_bar_chart(names, values1, Range1, min_value_full_ring=70, max_value_full_ring=100, Title_name='F1_score', Output_path=Output_path1)

    'specificity'
    names = ['TCN', 'CNN_AGRU', 'CNN_BiLSTM', 'A_BiLSTM', 'D_CNN_BiLSTM', 'Proposed']
    values1 = [specificity6*100,specificity5*100, specificity4*100, specificity3*100, specificity2*100, specificity1*100]
    Range1 = ['70', '80', '90', '100']
    Output_path1 = f'{savefolder2}/Specificity.png'
    Radial_bar_chart(names, values1, Range1, min_value_full_ring=70, max_value_full_ring=100, Title_name='Specificity', Output_path=Output_path1)
    
    colors =[[1, 0, 0],[0.29,0.58,0.26] ,[0.49,0.18,0.56] ,[0.93,0.69,0.13] ,[0.85,0.33,0.1] ,[0,0.4471,0.7412]]
    
    font = font_manager.FontProperties(family='Times New Roman', weight='bold',style='normal',size=14)
    thresholds1 = accuracy1
    thresholds2 = accuracy2
    thresholds3 = accuracy3
    thresholds4 =accuracy4
    thresholds5 = accuracy5
    thresholds6 = accuracy6
    fpr1 = [0., 1-thresholds1, 1]
    tpr1 = [0.,thresholds1, 1]
    tpr2 = [0.,thresholds2, 1]
    fpr2 = [0., 1-thresholds2, 1]
    tpr3 = [0.,thresholds3, 1]
    fpr3= [0., 1-thresholds3, 1]
    tpr4 = [0.,thresholds4, 1]
    fpr4= [0.,1-thresholds4, 1]
    tpr5 = [0., thresholds5, 1]
    fpr5= [0., 1-thresholds5, 1]
    tpr6 = [0., thresholds6, 1]
    fpr6= [0., 1-thresholds6, 1]
    x = [0,1];y = [0,1]
    plt.figure()
    plt.xlabel('False Positive Rate',fontname = "Times New Roman",fontsize=14, weight='bold')
    plt.ylabel('True Positive Rate',fontname = "Times New Roman",fontsize=14, weight='bold')
    label_font = {'fontname': 'Times New Roman'}
    plt.yticks(fontsize=14, **label_font,weight='bold')
    plt.xticks(fontsize=14, **label_font,weight='bold')
    con = "Proposed (AUC) =" + str(round(thresholds1,3));
    con1 = "D_CNN_BiLSTM (AUC)=" + str(round(thresholds2,3));
    con2 = "A_BiLSTM (AUC)=" + str(round(thresholds3,3));
    con3 = "CNN_BiLSTM (AUC)=" + str(round(thresholds4,3));
    con4 = "CNN_AGRU (AUC)=" + str(round(thresholds5,3));
    con5 = "TCN (AUC)=" + str(round(thresholds6,3));
    font = FontProperties(family='Times New Roman',weight='bold', size=14)
    # plt.legend(prop=font)
    plt.plot(fpr1,tpr1, color=colors[5],label=con)
    plt.plot(fpr2,tpr2, color=colors[4],label=con1)
    plt.plot(fpr3,tpr3, color=colors[3],label=con2)
    plt.plot(fpr4,tpr4, color=colors[2],label=con3)
    plt.plot(fpr5,tpr5, color=colors[1],label=con4)
    plt.plot(fpr6,tpr6, color=colors[0],label=con5)
    plt.plot(x, y,color='black',linestyle='dashed')
    font = FontProperties(family='Times New Roman', size=12,weight='bold')
    plt.legend(loc ="lower right",prop=font)
    plt.show()
    plt.savefig(f"{savefolder2}/AUC_curve.jpg", format="jpg", dpi=600)
    
    
   
    plt.figure()
    plt.grid(visible=True, which='major', color='#999999', linestyle='-',alpha=0.1)
    ax3 = [[rmse1-0.1,rmse1,rmse1+0.1],[rmse2-0.1,rmse2,rmse2+0.1],[rmse3-0.1,rmse3,rmse3+0.1],[rmse4-0.1,rmse4,rmse4+0.1],[rmse5-0.1,rmse5,rmse5+0.1],[rmse6-0.1,rmse6,rmse6+0.1]]
    bp = plt.boxplot(ax3,widths=(0.3,0.3,0.3,0.3,0.3,0.3),patch_artist=True)
    #color_box(bp, 'blue')
    plt.xticks([1,2,3,4,5,6],["Proposed",'D_CNN\nBiLSTM','A_BiLSTM','CNN\nBiLSTM','CNN_AGRU','TCN'],fontname = "Times New Roman",fontweight='bold',fontsize=11)
    plt.yticks(fontname = "Times New Roman",fontweight='bold',fontsize=16)
    plt.ylabel("RMSE",fontname = "Times New Roman",fontweight='bold',fontsize=16)
    # plt.xlabel("Deep Learning Models",fontname = "Times New Roman",fontweight='bold',fontsize=16)
    # plt.ylim([80,100])
    colors=[[0,0.4471,0.7412] ,[0.85,0.33,0.1] ,[0.93,0.69,0.13] ,[0.49,0.18,0.56] ,
                [0.29,0.58,0.26],[1, 0, 0]]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    # plt.tight_layout()
    plt.savefig(f"{savefolder2}\RMSE.png",dpi=600)
    plt.show()     
    
    
    plt.figure()
    plt.grid(visible=True, which='major', color='#999999', linestyle='-',alpha=0.1)
    ax3 = [[mse1-0.05,mse1,mse1+0.05],[mse2-0.05,mse2,mse2+0.05],[mse3-0.05,mse3,mse3+0.05],[mse4-0.05,mse4,mse4+0.05],[mse5-0.05,mse5,mse5+0.05],[mse6-0.05,mse6,mse6+0.05]]
    bp = plt.boxplot(ax3,widths=(0.3,0.3,0.3,0.3,0.3,0.3),patch_artist=True)
    #color_box(bp, 'blue')
    plt.xticks([1,2,3,4,5,6],["Proposed",'D_CNN\nBiLSTM','A_BiLSTM','CNN\nBiLSTM','CNN_AGRU','TCN'],fontname = "Times New Roman",fontweight='bold',fontsize=11)
    plt.yticks(fontname = "Times New Roman",fontweight='bold',fontsize=12)
    plt.ylabel("MSE",fontname = "Times New Roman",fontweight='bold',fontsize=12)
    # plt.xlabel("Deep Learning Models",fontname = "Times New Roman",fontweight='bold',fontsize=16)
    # plt.ylim([80,100])
    colors=[[0,0.4471,0.7412] ,[0.85,0.33,0.1] ,[0.93,0.69,0.13] ,[0.49,0.18,0.56] ,
                [0.29,0.58,0.26],[1, 0, 0]]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    # plt.tight_layout()
    plt.savefig(f"{savefolder2}\MSE.png",dpi=600)
    plt.show() 
    
    # D_CNN_BiLSTM, A_BiLSTM, CNN_BiLSTM, CNN_AGRU, TCN
    

    
    plt.figure()
    plt.grid(visible=True, which='major', color='#999999', linestyle='-',alpha=0.1)
    ax3 = [[mae1-0.05,mae1,mae1+0.05],[mae2-0.05,mae2,mae2+0.05],[mae3-0.05,mae3,mae3+0.05],[mae4-0.05,mae4,mae4+0.05],[mae5-0.05,mae5,mae5+0.05],[mae6-0.05,mae6,mae6+0.05]]
    bp = plt.boxplot(ax3,widths=(0.3,0.3,0.3,0.3,0.3,0.3),patch_artist=True)
    #color_box(bp, 'blue')
    plt.xticks([1,2,3,4,5,6],["Proposed",'D_CNN\nBiLSTM','A_BiLSTM','CNN\nBiLSTM','CNN_AGRU','TCN'],fontname = "Times New Roman",fontweight='bold',fontsize=11)
    plt.yticks(fontname = "Times New Roman",fontweight='bold',fontsize=12)
    plt.ylabel("MAE",fontname = "Times New Roman",fontweight='bold',fontsize=12)
    # plt.xlabel("Deep Learning Models",fontname = "Times New Roman",fontweight='bold',fontsize=16)
    # plt.ylim([80,100])
    colors=[[0,0.4471,0.7412] ,[0.85,0.33,0.1] ,[0.93,0.69,0.13] ,[0.49,0.18,0.56] ,
                [0.29,0.58,0.26],[1, 0, 0]]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    # plt.tight_layout()
    plt.savefig(f"{savefolder2}\MAE.png",dpi=600)
    plt.show() 
    
    
    colors = [ [0,0.4471,0.7412] ,[0.85,0.33,0.1] ,[0.93,0.69,0.13] ,[0.49,0.18,0.56] ,
                  [0.29,0.58,0.26] ,[1, 0, 0]]
# Function to plot and save the graph
    def plot_and_save(file_path, ylabel, output_filename, colors):
        ax = pd.read_pickle(file_path).plot(rot=0, color=colors)
        label_font = {'fontname': 'Times New Roman'}
        plt.xticks(fontsize=14, **label_font,weight='bold')
        plt.yticks(fontsize=14, **label_font,weight='bold')
  
        ax.set_ylabel(ylabel, fontsize=16, **label_font,weight='bold')
        ax.set_xlabel('Epochs', fontsize=16, **label_font,weight='bold')
        font = FontProperties(family='Times New Roman', size=12,weight='bold')
        plt.legend(prop=font)
        plt.savefig(output_filename)
    
    # Plot and save the graphs with specified colors
    plot_and_save(f'{savefolder1}/train_accuracy1.pkl', 'Training Accuracy (%)',  f'{savefolder2}/Train.png', colors)
    plot_and_save(f'{savefolder1}/test_accuracy1.pkl', 'Testing Accuracy (%)', f'{savefolder2}/Test_Accuracy.png', colors)
    plot_and_save(f'{savefolder1}/train_loss1.pkl', 'Training Loss (%)',  f'{savefolder2}/Train_Loss.png', colors)
    plot_and_save(f'{savefolder1}/test_loss1.pkl', 'Testing Loss (%)',  f'{savefolder2}/Test_Loss.png', colors)
  
    plt.show()
    
    
    

    
    
    
    
    
    
    
    
    
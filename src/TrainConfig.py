import os

class Config:
    TRAIN_DIRECTORY = r"data\cohort_24h_srl_rnn_new2\train.parquet"
    TEST_DIRECTORY = r"data\cohort_24h_srl_rnn_new2\test.parquet"
    VAL_DIRECTORY = r"data\cohort_24h_srl_rnn_new2\val.parquet"
    SAVE_PATH = './checkpoints'  
    
    STATE_DIM = 17  
    ACTION_DIM = 180   
    DISEASE_DIM = 2000  
    
    HIDDEN_DIM = 256     
    EMBED_DIM = 64  
    EPOCHS = 50
    BATCH_SIZE = 64
    LR_ACTOR = 1e-4      
    LR_CRITIC = 1e-3     
    GAMMA = 0.99         
    TAU = 0.005          
    
    # The paper found optimal epsilor to be around 0.5 - 0.6
    # Higher epsilor mean means closer to doctor behavior
    # TODO: Test different values
    EPSILON = 0.6        
    
    VAL_FREQ = 5
    
    def __init__(self):
        if not os.path.exists(self.SAVE_PATH):
            os.makedirs(self.SAVE_PATH)
import numpy as np
import torch
from torch.utils.data import TensorDataset

EPS = 1e-5


class TopTaggingDataset(TensorDataset):
    """
    Top-tagging dataset, stored as dense tensors which are zero-padded along the constituent
    direction. The zero-padding is removed in dense_to_sparse_jet after loading a batch.

    Structure of the elements
    fourmomenta : torch.tensor of shape (num_particles_max, 4)
        4-momenta of jet constituents in the format (E, px, py, pz)
    label : torch.tensor of shape ()
        label of the jet (0=QCD, 1=top)
    """

    def __init__(self, filename, mode):
        """
        Parameters
        ----------
        filename : str
            Path to file in npz format where the dataset in stored
        mode : {"train", "test", "val"}
            Purpose of the dataset
            Train, test and validation datasets are already seperated in the specified file
        """
        data = np.load(filename)
        kinematics = torch.from_numpy(data[f"kinematics_{mode}"])
        labels = torch.from_numpy(data[f"labels_{mode}"])
        super().__init__(kinematics, labels)

    def __getitems__(self, indices):
        # load the full batch at once, which is much faster than collating single jets
        return self[indices]

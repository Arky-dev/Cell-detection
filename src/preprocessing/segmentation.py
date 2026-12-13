import numpy as np
import cv2


def binarize_glissante(image, N=8):

    L = len(image)
    vote1 = np.zeros_like(image)
    vote2 = np.zeros_like(image)
    vote3 = np.zeros_like(image)
    vote4 = np.zeros_like(image)

    for i in range(N):
        for j in range(N):
                subimg = image[i*L//N:(i+1)*L//N, j*L//N:(j+1)*L//N]
                ret, otsu_thresh = cv2.threshold(
                    subimg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                if np.corrcoef(otsu_thresh[:-1,:].flatten(), otsu_thresh[1:,:].flatten())[0, 1] >= 0.5:
                    vote1[i*L//N:(i+1)*L//N, j*L//N:(j+1)*L//N] = otsu_thresh

    for i in range(N - 1):
        for j in range(N - 1):
            subimg = image[L//(2*N) + i*L//N:L//(2*N) +(i+1)*L//N, L//(2*N) + j*L//N:L//(2*N) +(j+1)*L//N]
            ret, otsu_thresh = cv2.threshold(
                subimg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if np.corrcoef(otsu_thresh[:-1,:].flatten(), otsu_thresh[1:,:].flatten())[0, 1] >= 0.5:
                vote2[L//(2*N) + i*L//N:L//(2*N)+(i+1)*L//N, L//(2*N) + j*L//N:L//(2*N)+(j+1)*L//N] = otsu_thresh

    for i in range(N):
        for j in range(N - 1):
            subimg = image[ i*L//N: (i+1)*L//N, L//(2*N) + j*L//N:L//(2*N) +(j+1)*L//N]
            ret, otsu_thresh = cv2.threshold(
                subimg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if np.corrcoef(otsu_thresh[:-1,:].flatten(), otsu_thresh[1:,:].flatten())[0, 1] >= 0.5:
                vote3[ i*L//N:(i+1)*L//N, L//(2*N) + j*L//N:L//(2*N)+(j+1)*L//N] = otsu_thresh

    for i in range(N - 1):
        for j in range(N):
            subimg = image[L//(2*N) + i*L//N:L//(2*N) +(i+1)*L//N,  j*L//N:(j+1)*L//N]
            ret, otsu_thresh = cv2.threshold(
                subimg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if np.corrcoef(otsu_thresh[:-1,:].flatten(), otsu_thresh[1:,:].flatten())[0, 1] >= 0.5:
                vote4[L//(2*N) + i*L//N:L//(2*N)+(i+1)*L//N, j*L//N:(j+1)*L//N] = otsu_thresh

    
    votes = ((vote1 == 255).astype(int) +
            (vote2 == 255).astype(int) +
            (vote3 == 255).astype(int) +
            (vote4 == 255).astype(int))

    largeur = L // (2*N)

    mask_bord = np.zeros_like(votes, dtype=bool)
    mask_bord[:, :largeur] = True
    mask_bord[:, -largeur:] = True
    mask_bord[:largeur, :] = True
    mask_bord[-largeur:, :] = True

    mask = np.where(mask_bord, votes >= 2, votes >= 3)

    image = np.zeros_like(image)
    image[mask] = 255

    #les coins
    image[:largeur, :largeur] = vote1[:largeur, :largeur]
    image[:largeur, -largeur:] = vote1[:largeur, -largeur:]
    image[-largeur:, :largeur] = vote1[-largeur:, :largeur]
    image[-largeur:, -largeur:] = vote1[-largeur:, -largeur:]

    return image
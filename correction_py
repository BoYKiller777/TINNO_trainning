import cv2 as cv
import numpy as np

#方位排序
def find_pts(pts):
    # 1. 初始化一个全零的 4x2 矩阵
    rect = np.zeros((4, 2), dtype="float32")
    
    # 2. 计算 X+Y 的和，左上角的和最小，右下角的和最大
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # 左上角
    rect[3] = pts[np.argmax(s)]  # 右下角
    
    # 3. 计算 X-Y 的差，右上角的差最小，左下角的差最大
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 右上角
    rect[2] = pts[np.argmax(diff)]  # 左下角
    
    return rect
#读取图像
img = cv.imread(r"D:\Rao\data\work\database\opencv\newer_train\75708-main\opencv_test\standard_test\doc.jpg")
img = cv.resize(img, None, fx =0.3, fy = 0.3)
height, width = img.shape[:2]
#灰度化、高斯滤波、边缘检测
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
gauss = cv.GaussianBlur(gray, (3,3), 1)
canny = cv.Canny(gauss, 50, 150)
#轮廓检测并绘制闭合填充轮廓
contours, hierarchy = cv.findContours(canny, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
show_contours = np.zeros((height, width), np.uint8)
cv.drawContours(show_contours, contours, -1, (255, 0, 255), -1)
#开运算消除噪点及多余轮廓
kernel = np.ones((5,5), np.uint8)
open = cv.morphologyEx(show_contours,cv.MORPH_OPEN, kernel)
#再次检测轮廓并进行多边形拟合，绘制轮廓线
contours, hierarchy = cv.findContours(open, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
for contour in contours:
    epsilon = 0.01 * cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, epsilon, True)
    cv.drawContours(img, [approx], -1, (0, 255, 0), 1)
#将多边形顶点按方位排序并计算矫正矩阵
pts1 = approx.reshape(-1, 2)
pts1 = find_pts(pts1)
print(pts1)
pts2 = np.float32([[0,0], [width, 0], [0, height], [width, height]])
M = cv.getPerspectiveTransform(pts1, pts2)
print(M.shape)
final = cv.warpPerspective(img, M, (width,height))
#显示每个步骤的图像
cv.imshow("gray", gray)
cv.imshow("gauss", gauss)
cv.imshow("canny", canny)
cv.imshow("contours", show_contours)
cv.imshow("open", open)
cv.imshow("corners", img)
cv.imshow("final",final)
cv.waitKey()

# while 1:
#     key = cv.waitKey(1)
#     if key == ord('k'):break


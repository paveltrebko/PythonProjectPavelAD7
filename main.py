
import  PytonClass
def main():
    train_dir='C:/Users/admin/Desktop/images_Artical/images'
    test_dir='C:/Users/admin/Desktop/images_Artical/test'
    epochs=10
    train_new_model=True

    classifier= PytonClass.ImageClassifier(train_dir, test_dir)
    if train_new_model:
       print("Подготовка данных...")
       classifier.prepare_data()
       print("Построение модели")
       classifier.build_model()
       print("Обучение модели")
       history=classifier.train(epochs=epochs)
    else:
        print("Загрузка данных...")
        classifier.prepare_data()
        print("Использование существующей модели...")
    print("Классификация иззображений...")
    results = classifier.predict_test_folder()

    if results:
        classifier.plot_results(results)

        with open('classification_results.txt','w',encoding='utf-8') as f:
            f.write("Результаты классификации:\n")
            f.write("="*50+"\n")
            for result in results:
                f.write(f"{result['filename']}: {result['predicted_class']} " 
                        f"(уверенность: {result['confidence']:.2%})\n")
            print("\nРезультаты сохранены в 'classification_results.txt' и 'classification_results.png'")
    else:
        print("Не удалось получить результаты классификации")
if __name__ == "__main__":
     main()




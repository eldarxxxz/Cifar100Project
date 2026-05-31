import streamlit as st
import requests


def check_cifar100():
    api_url = 'http://127.0.0.1:8000/cifar100/predict'

    st.title('CIFAR-100 Сүрөт Классификациясы')
    st.write('Сүрөт жүктөп, анын эмне экенин аныктаңыз')

    upload_file = st.file_uploader('Сүрөттү тандаңыз', type=['png', 'jpg', 'jpeg'])

    if upload_file is not None:
        st.image(upload_file, caption='Жүктөлгөн сүрөт', use_column_width=True)

        if st.button('Аныктоо'):
            try:
                files = {
                    'image': (upload_file.name, upload_file.getvalue(), upload_file.type)
                }

                with st.spinner('Модель ойлонуп жатат...'):
                    response = requests.post(api_url, files=files)

                if response.status_code == 200:
                    result = response.json()

                    prediction = result.get('prediction')
                    st.success(f'Модель бул: **{prediction}** деп тапты!')
                else:
                    st.error(f'Серверден ката кетти: {response.status_code}')
                    st.write(response.text)

            except requests.exceptions.ConnectionError:
                st.error('Ката: FastAPI сервери иштебей жатат (127.0.0.1:8000)')
            except Exception as e:
                st.error(f'Күтүлбөгөн ката: {e}')


if __name__ == '__main__':
    check_cifar100()